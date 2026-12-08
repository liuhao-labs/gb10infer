"""Teacher-forced fidelity of the target and first MTP proposal on identical token prefixes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from gb10infer import Engine, ops
from gb10infer.cache import Batch

EXTRA = ("鲁迅在《故乡》写到闰土。举一个细节解释两个人关系的变化。",
         "Ein Zug fährt zwei Stunden mit 75 km/h. Wie weit fährt er?",
         "Write a short Go example that uses a context deadline to stop a goroutine.",
         "Why does the product of two negative numbers have a positive sign?",
         "اكتب جملة قصيرة تشرح لماذا يتغير طول الظل خلال النهار.",
         "Describe the difference between a database transaction and an HTTP session.")


def workloads(path, tokenizer):
    report = json.loads(path.read_text())
    specs = [(report, 8), (report["counting_control"], 8), (report["held_out"], 8)]
    sequences = [p + t[:12] for suite, b in specs for p, t in zip(suite["prompts"], suite["cases"][str(b)]["token_ids"])]
    sequences.extend(tokenizer.encode(text, add_special_tokens=False) for text in EXTRA)
    return sequences


def run(e, ids, all_pos):
    rows, stats = [], []
    for seq, pos in zip(ids, all_pos):
        slot = e.cache.acquire(len(seq))
        try:
            hidden, draft = [], []
            for i in range(0, len(seq) - 1, 11):
                x = seq[i:min(i + 11, len(seq) - 1)]
                data = [(slot, i, len(x), False)]
                h = e.runner.forward(e._ids(x), Batch(e.cache, data))
                shifted = seq[i + 1:i + len(x) + 1]
                dh = e.runner.forward(e._ids(shifted), Batch(e.cache, data, draft=True), h)
                hidden.append(h)
                draft.append(dh)
            h, dh = torch.cat(hidden)[pos], torch.cat(draft)[pos]
            logits = e.runner.logits(h)
            candidates = ops.draft_candidates(logits, e._ids(range(len(pos))), e.draft_vocab_prefix)
            proposals = e.runner.propose(dh, candidates, e.draft_vocab_prefix)
            tokens = e._ids([seq[j + 1] for j in pos])
            stats.append({"argmax": logits.argmax(1).tolist(), "draft_top1": proposals.tolist(),
                          "next_token_nll": F.cross_entropy(logits.float(), tokens, reduction="none").tolist()})
            rows.append(logits.cpu())
        finally:
            e.cache.release(slot)
    return rows, stats


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--extension", type=Path)
    p.add_argument("--workload", type=Path, required=True, help="a BF16 bench_native run with both additional suites")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mtp", type=int, choices=(1, 2, 3, 4), default=2)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fp8", choices=("off", "draft", "linear"), default="off")
    mode.add_argument("--mlp-nvfp4", choices=("w4a16", "w4a4"))
    p.add_argument("--mtp-w4a16", action="store_true")
    p.add_argument("--gdn-input-w4a16", action="store_true")
    a = p.parse_args()
    options = {"gdn_input_w4a16": True} if a.gdn_input_w4a16 else {}
    e = Engine(a.model, max_model_len=1024, max_seqs=1, mtp_depth=a.mtp, extension=a.extension,
               draft_vocab_prefix=32768, defer_gdn=True, cuda_graphs=False, fp8=a.fp8,
               mlp_nvfp4=a.mlp_nvfp4, mtp_w4a16=a.mtp_w4a16, **options)
    try:
        seqs = workloads(a.workload, e.tokenizer)
        positions = [torch.linspace(0, len(s) - 2, min(16, len(s) - 1)).round().long().tolist() for s in seqs]
        rows, stats = run(e, seqs, positions)
        if a.fp8 == "off" and not a.mlp_nvfp4 and not a.mtp_w4a16 and not a.gdn_input_w4a16:
            torch.save({"revision": a.model.name, "sequences": seqs, "positions": positions, "rows": rows,
                        "stats": stats}, a.reference)
        ref = torch.load(a.reference, weights_only=True, map_location="cpu")
        if (ref["revision"], ref["sequences"], ref["positions"]) != (a.model.name, seqs, positions):
            raise ValueError("different model or teacher-forced inputs")
        details = []
        total, match, draft_match, identical = 0, 0, 0, 0
        all_kl, all_cos, all_nll, all_ref = [], [], [], []
        for scores, gold, measured, base in zip(rows, ref["rows"], stats, ref["stats"]):
            new, old = scores.float().cuda(), gold.float().cuda()
            logp, logq = old.log_softmax(1), new.log_softmax(1)
            kl = (logp.exp() * (logp - logq)).sum(1).tolist()
            cosine = F.cosine_similarity(new, old, dim=1).tolist()
            mask = new.argmax(1) == old.argmax(1)
            total += len(kl)
            match += int(mask.sum())
            identical += int((scores.view(torch.int16) == gold.view(torch.int16)).all(1).sum())
            draft_match += sum(i == j for i, j in zip(measured["draft_top1"], base["draft_top1"]))
            all_kl.extend(kl)
            all_cos.extend(cosine)
            all_nll.extend(measured["next_token_nll"])
            all_ref.extend(base["next_token_nll"])
            details.append(dict(measured, kl_bf16_to_candidate=kl, cosine=cosine))
        result = {"fp8": a.fp8, "revision": a.model.name, "sequences": seqs, "positions": positions, "rows": details,
                  "summary": {"positions": total, "target_top1_matches": match, "bitwise_equal_logit_rows": identical,
                              "draft_top1_matches": draft_match, "mean_kl": sum(all_kl) / total,
                              "mean_cosine": sum(all_cos) / total, "min_cosine": min(all_cos),
                              "mean_next_token_nll": sum(all_nll) / total, "reference_nll": sum(all_ref) / total}}
        if a.mlp_nvfp4:
            result["target_mlp_nvfp4"] = a.mlp_nvfp4
        digest = hashlib.sha256()
        for logits in rows:
            digest.update(logits.contiguous().view(torch.uint8).numpy())
        result["target_logits_sha256"] = digest.hexdigest()
        result["mtp_w4a16"] = a.mtp_w4a16
        result["gdn_input_w4a16"] = a.gdn_input_w4a16
        result["mtp"] = a.mtp
        print(result["summary"], flush=True)
        a.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        e.close()


if __name__ == "__main__":
    main()
