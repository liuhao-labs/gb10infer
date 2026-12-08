#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <torch/extension.h>

#include <arpa/inet.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kSlots = 4;
constexpr uint32_t kSlotMask = kSlots - 1;
constexpr uint32_t kCtrlSlots = 8;
constexpr uint32_t kCtrlSlotMask = kCtrlSlots - 1;
constexpr uint32_t kCtrlSlotBytes = 16384;
constexpr uint32_t kRqDepth = 256;
constexpr uint32_t kSqDepth = 256;
constexpr uint32_t kSqSigInterval = 32;
constexpr uint32_t kMaxChannels = 8;

struct alignas(64) TxDesc {
    uint64_t seq;
    uint32_t nbytes;
    uint32_t flags;
};

struct alignas(64) SyncState {
    TxDesc tx[kSlots];
    alignas(64) uint64_t rx_seq;
    alignas(64) uint64_t gpu_seq;
};

struct RailWireMeta {
    uint32_t qpn;
    uint16_t lid;
    uint16_t pad;
    uint8_t gid[16];
    uint32_t recv_rkey;
    uint32_t pad2;
    uint64_t recv_addr;
};

struct HandshakeMeta {
    uint32_t magic;
    uint32_t num_channels;
    RailWireMeta data_channels[kMaxChannels];
    RailWireMeta ctrl_rail;
};

struct Rail {
    std::string hca_name;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* scq = nullptr;
    ibv_cq* rcq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* send_mr = nullptr;
    ibv_mr* recv_mr = nullptr;
    uint32_t max_inline = 0;
    ibv_mtu active_mtu = IBV_MTU_1024;
    int gid_index = 3;
    ibv_gid local_gid{};
    uint32_t peer_qpn = 0;
    uint32_t peer_rkey = 0;
    uint64_t peer_addr = 0;
    uint32_t sq_unsignaled = 0;
    uint32_t sq_pending_sig = 0;
    uint32_t rq_posted = 0;
    uint64_t rx_seen = 0;
    bool owns_dev = true;

    void open(const std::string& name, int gid_idx, void* send_buf, void* recv_buf, size_t buf_bytes,
              bool relaxed_ordering, Rail* share_from = nullptr) {
        hca_name = name;
        gid_index = gid_idx;
        if (share_from != nullptr) {
            owns_dev = false;
            ctx = share_from->ctx;
            pd = share_from->pd;
            send_mr = share_from->send_mr;
            recv_mr = share_from->recv_mr;
            active_mtu = share_from->active_mtu;
            local_gid = share_from->local_gid;
        } else {
            owns_dev = true;
            int num_devs = 0;
            ibv_device** list = ibv_get_device_list(&num_devs);
            if (!list) throw std::runtime_error("ibv_get_device_list failed");
            ibv_device* dev = nullptr;
            for (int i = 0; i < num_devs; ++i) {
                if (name == ibv_get_device_name(list[i])) {
                    dev = list[i];
                    break;
                }
            }
            if (!dev) {
                ibv_free_device_list(list);
                throw std::runtime_error("RDMA device not found: " + name);
            }
            ctx = ibv_open_device(dev);
            ibv_free_device_list(list);
            if (!ctx) throw std::runtime_error("ibv_open_device failed: " + name);

            ibv_port_attr port_attr{};
            if (ibv_query_port(ctx, 1, &port_attr) != 0) {
                throw std::runtime_error("ibv_query_port failed: " + name);
            }
            if (port_attr.state != IBV_PORT_ACTIVE) {
                throw std::runtime_error("RDMA port not active: " + name);
            }
            active_mtu = port_attr.active_mtu;
            if (ibv_query_gid(ctx, 1, gid_index, &local_gid) != 0) {
                throw std::runtime_error("ibv_query_gid failed: " + name);
            }

            pd = ibv_alloc_pd(ctx);
            if (!pd) throw std::runtime_error("ibv_alloc_pd failed");

            int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
#ifdef IBV_ACCESS_RELAXED_ORDERING
            if (relaxed_ordering) {
                access |= IBV_ACCESS_RELAXED_ORDERING;
            }
#endif
            send_mr = ibv_reg_mr(pd, send_buf, buf_bytes, access);
            recv_mr = ibv_reg_mr(pd, recv_buf, buf_bytes, access);
            if (!send_mr || !recv_mr) {
                if (send_mr) { ibv_dereg_mr(send_mr); send_mr = nullptr; }
                if (recv_mr) { ibv_dereg_mr(recv_mr); recv_mr = nullptr; }
                // Fallback without relaxed ordering if kernel/HCA rejects it.
                int fallback = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                send_mr = ibv_reg_mr(pd, send_buf, buf_bytes, fallback);
                recv_mr = ibv_reg_mr(pd, recv_buf, buf_bytes, fallback);
            }
            if (!send_mr || !recv_mr) {
                throw std::runtime_error("ibv_reg_mr failed on " + name + " (errno=" + std::to_string(errno) + ")");
            }
        }

        scq = ibv_create_cq(ctx, kSqDepth * 2, nullptr, nullptr, 0);
        rcq = ibv_create_cq(ctx, kRqDepth * 2, nullptr, nullptr, 0);
        if (!scq || !rcq) throw std::runtime_error("ibv_create_cq failed");

        ibv_qp_init_attr init_attr{};
        init_attr.send_cq = scq;
        init_attr.recv_cq = rcq;
        init_attr.qp_type = IBV_QPT_RC;
        init_attr.sq_sig_all = 0;
        init_attr.cap.max_send_wr = kSqDepth;
        init_attr.cap.max_recv_wr = kRqDepth;
        init_attr.cap.max_send_sge = 1;
        init_attr.cap.max_recv_sge = 1;
        init_attr.cap.max_inline_data = 256;
        qp = ibv_create_qp(pd, &init_attr);
        if (!qp) {
            init_attr.cap.max_inline_data = 64;
            qp = ibv_create_qp(pd, &init_attr);
        }
        if (!qp) throw std::runtime_error("ibv_create_qp failed: " + name);
        max_inline = init_attr.cap.max_inline_data;

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            throw std::runtime_error("ibv_modify_qp INIT failed");
        }
    }

    RailWireMeta local_meta(void* recv_buf) const {
        RailWireMeta m{};
        m.qpn = qp->qp_num;
        m.lid = 0;
        std::memcpy(m.gid, local_gid.raw, 16);
        m.recv_rkey = recv_mr->rkey;
        m.recv_addr = reinterpret_cast<uint64_t>(recv_buf);
        return m;
    }

    void connect(const RailWireMeta& peer) {
        peer_qpn = peer.qpn;
        peer_rkey = peer.recv_rkey;
        peer_addr = peer.recv_addr;

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = active_mtu;
        attr.dest_qp_num = peer.qpn;
        attr.rq_psn = 0;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        std::memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);
        attr.ah_attr.grh.sgid_index = gid_index;
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = 0;
        attr.ah_attr.dlid = 0;
        attr.ah_attr.sl = 0;
        attr.ah_attr.port_num = 1;
        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                       IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) {
            throw std::runtime_error("ibv_modify_qp RTR failed on " + hca_name + " errno=" + std::to_string(errno));
        }

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = 0;
        attr.max_rd_atomic = 1;
        int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                       IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        if (ibv_modify_qp(qp, &attr, rts_mask) != 0) {
            throw std::runtime_error("ibv_modify_qp RTS failed on " + hca_name);
        }

        replenish_rq(kRqDepth);
    }

    inline void replenish_rq(uint32_t target) {
        while (rq_posted < target) {
            ibv_recv_wr wr{};
            ibv_recv_wr* bad = nullptr;
            wr.wr_id = 0;
            wr.sg_list = nullptr;
            wr.num_sge = 0;
            if (ibv_post_recv(qp, &wr, &bad) != 0) {
                throw std::runtime_error("ibv_post_recv failed on " + hca_name);
            }
            ++rq_posted;
        }
    }

    inline void post_write_imm(uint64_t local_addr, uint64_t remote_offset, uint32_t length, uint32_t imm) {
        if (sq_pending_sig > 0) {
            ibv_wc wc[8];
            int n = ibv_poll_cq(scq, 8, wc);
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    throw std::runtime_error("RDMA SQ error status=" + std::to_string(wc[i].status));
                }
                --sq_pending_sig;
            }
        }

        ibv_sge sge{};
        sge.addr = local_addr;
        sge.length = length;
        sge.lkey = send_mr->lkey;

        ibv_send_wr wr{};
        ibv_send_wr* bad = nullptr;
        wr.wr_id = imm;
        wr.sg_list = length > 0 ? &sge : nullptr;
        wr.num_sge = length > 0 ? 1 : 0;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = peer_addr + remote_offset;
        wr.wr.rdma.rkey = peer_rkey;
        wr.send_flags = 0;
        if (length <= max_inline) {
            wr.send_flags |= IBV_SEND_INLINE;
        }
        ++sq_unsignaled;
        if (sq_unsignaled >= kSqSigInterval) {
            while (sq_pending_sig >= 2) {
                ibv_wc wc{};
                int n = ibv_poll_cq(scq, 1, &wc);
                if (n > 0) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error("RDMA SQ wait error status=" + std::to_string(wc.status));
                    }
                    --sq_pending_sig;
                }
            }
            wr.send_flags |= IBV_SEND_SIGNALED;
            sq_unsignaled = 0;
            ++sq_pending_sig;
        }
        if (ibv_post_send(qp, &wr, &bad) != 0) {
            throw std::runtime_error("ibv_post_send failed on " + hca_name + " errno=" + std::to_string(errno));
        }
    }

    void close() {
        if (qp) ibv_destroy_qp(qp);
        if (scq) ibv_destroy_cq(scq);
        if (rcq) ibv_destroy_cq(rcq);
        if (owns_dev) {
            if (send_mr) ibv_dereg_mr(send_mr);
            if (recv_mr) ibv_dereg_mr(recv_mr);
            if (pd) ibv_dealloc_pd(pd);
            if (ctx) ibv_close_device(ctx);
        }
        qp = nullptr; send_mr = recv_mr = nullptr; scq = rcq = nullptr; pd = nullptr; ctx = nullptr;
    }
};

// ---------------- CUDA Device Primitives ----------------

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__global__ void k_copy_and_signal_1cta(const uint8_t* __restrict__ src,
                                       uint8_t* __restrict__ send_base,
                                       size_t slot_stride,
                                       uint32_t nbytes,
                                       SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;

    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        d4[i] = s4[i];
    }
    uint32_t tail_off = nvec << 4;
    for (uint32_t i = tail_off + threadIdx.x; i < nbytes; i += blockDim.x) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sync->tx[slot].nbytes = nbytes;
        sync->tx[slot].flags = 0;
        sync->gpu_seq = seq;
        __threadfence_system();
        st_release_sys_u64(&sync->tx[slot].seq, seq);
    }
}

__global__ void k_copy_grid(const uint8_t* __restrict__ src,
                            uint8_t* __restrict__ send_base,
                            size_t slot_stride,
                            uint32_t nbytes,
                            const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = tid; i < nvec; i += stride) {
        d4[i] = s4[i];
    }
    uint32_t tail_off = nvec << 4;
    for (uint32_t i = tail_off + tid; i < nbytes; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_copy_and_signal_grid(const uint8_t* __restrict__ src,
                                       uint8_t* __restrict__ send_base,
                                       size_t slot_stride,
                                       uint32_t nbytes,
                                       SyncState* __restrict__ sync,
                                       uint32_t* __restrict__ arrive_dev) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = tid; i < nvec; i += stride) {
        d4[i] = s4[i];
    }
    uint32_t tail_off = nvec << 4;
    for (uint32_t i = tail_off + tid; i < nbytes; i += stride) {
        dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t done = atomicAdd(arrive_dev, 1u) + 1u;
        if (done == gridDim.x) {
            *arrive_dev = 0u;
            sync->tx[slot].nbytes = nbytes;
            sync->tx[slot].flags = 0u;
            sync->gpu_seq = seq;
            __threadfence_system();
            st_release_sys_u64(&sync->tx[slot].seq, seq);
        }
    }
}

__global__ void k_signal_only(uint32_t nbytes, SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    sync->tx[slot].nbytes = nbytes;
    sync->tx[slot].flags = 0;
    sync->gpu_seq = seq;
    __threadfence_system();
    st_release_sys_u64(&sync->tx[slot].seq, seq);
}

__global__ void k_wait_only(const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
        asm volatile("nanosleep.u32 64;");
    }
}

__device__ __forceinline__ uint32_t add_bf16x2_in_fp32(uint32_t a_bits, uint32_t b_bits) {
    __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&a_bits);
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&b_bits);
    float2 af = __bfloat1622float2(a);
    float2 bf = __bfloat1622float2(b);
    __nv_bfloat162 c = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
    return *reinterpret_cast<const uint32_t*>(&c);
}

__global__ void k_wait_reduce_bf16_1cta(const uint8_t* __restrict__ send_base,
                                        const uint8_t* __restrict__ recv_base,
                                        size_t slot_stride,
                                        __nv_bfloat16* __restrict__ out,
                                        uint32_t numel,
                                        const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    uint32_t nvec = numel >> 3;
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        uint4 c;
        c.x = add_bf16x2_in_fp32(a.x, b.x);
        c.y = add_bf16x2_in_fp32(a.y, b.y);
        c.z = add_bf16x2_in_fp32(a.z, b.z);
        c.w = add_bf16x2_in_fp32(a.w, b.w);
        o4[i] = c;
    }
}

__global__ void k_reduce_bf16_grid(const uint8_t* __restrict__ send_base,
                                   const uint8_t* __restrict__ recv_base,
                                   size_t slot_stride,
                                   __nv_bfloat16* __restrict__ out,
                                   uint32_t numel,
                                   const SyncState* __restrict__ sync) {
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t nvec = numel >> 3;
    for (uint32_t i = tid; i < nvec; i += stride) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        uint4 c;
        c.x = add_bf16x2_in_fp32(a.x, b.x);
        c.y = add_bf16x2_in_fp32(a.y, b.y);
        c.z = add_bf16x2_in_fp32(a.z, b.z);
        c.w = add_bf16x2_in_fp32(a.w, b.w);
        o4[i] = c;
    }
}

__global__ void k_wait_reduce_fp32_to_bf16_1cta(const uint8_t* __restrict__ send_base,
                                                const uint8_t* __restrict__ recv_base,
                                                size_t slot_stride,
                                                __nv_bfloat16* __restrict__ out,
                                                uint32_t numel,
                                                const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint2* o2 = reinterpret_cast<uint2*>(out);
    uint32_t nvec = numel >> 2;
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        float4 af = *reinterpret_cast<const float4*>(&a);
        float4 bf = *reinterpret_cast<const float4*>(&b);
        __nv_bfloat162 c0 = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
        __nv_bfloat162 c1 = __floats2bfloat162_rn(af.z + bf.z, af.w + bf.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&c0);
        u.y = *reinterpret_cast<const uint32_t*>(&c1);
        o2[i] = u;
    }
}

__global__ void k_reduce_fp32_to_bf16_grid(const uint8_t* __restrict__ send_base,
                                           const uint8_t* __restrict__ recv_base,
                                           size_t slot_stride,
                                           __nv_bfloat16* __restrict__ out,
                                           uint32_t numel,
                                           const SyncState* __restrict__ sync) {
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint2* o2 = reinterpret_cast<uint2*>(out);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t nvec = numel >> 2;
    for (uint32_t i = tid; i < nvec; i += stride) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        float4 af = *reinterpret_cast<const float4*>(&a);
        float4 bf = *reinterpret_cast<const float4*>(&b);
        __nv_bfloat162 c0 = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
        __nv_bfloat162 c1 = __floats2bfloat162_rn(af.z + bf.z, af.w + bf.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&c0);
        u.y = *reinterpret_cast<const uint32_t*>(&c1);
        o2[i] = u;
    }
}

__global__ void k_wait_copy_peer_1cta(const uint8_t* __restrict__ recv_base,
                                      size_t slot_stride,
                                      uint8_t* __restrict__ out,
                                      uint32_t nbytes,
                                      const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const uint8_t* src = recv_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        o4[i] = ld_cv_u4(s4 + i);
    }
    uint32_t tail_off = nvec << 4;
    for (uint32_t i = tail_off + threadIdx.x; i < nbytes; i += blockDim.x) {
        out[i] = *reinterpret_cast<const volatile uint8_t*>(src + i);
    }
}

__global__ void k_copy_peer_grid(const uint8_t* __restrict__ recv_base,
                                 size_t slot_stride,
                                 uint8_t* __restrict__ out,
                                 uint32_t nbytes,
                                 const SyncState* __restrict__ sync) {
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint8_t* src = recv_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (uint32_t i = tid; i < nvec; i += stride) {
        o4[i] = ld_cv_u4(s4 + i);
    }
    uint32_t tail_off = nvec << 4;
    for (uint32_t i = tail_off + tid; i < nbytes; i += stride) {
        out[i] = *reinterpret_cast<const volatile uint8_t*>(src + i);
    }
}

__device__ __forceinline__ void hc_combine_vec8(uint4 out_bf16x8,
                                                uint32_t row,
                                                uint32_t col_vec,
                                                const __nv_bfloat16* __restrict__ streams,
                                                const __nv_bfloat16* __restrict__ injection,
                                                __nv_bfloat16* __restrict__ next_streams) {
    const uint32_t* o32 = reinterpret_cast<const uint32_t*>(&out_bf16x8);
    float2 of[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        of[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o32[k]));
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float gain = __bfloat162float(injection[row * 4 + b]);
        size_t base_vec = (static_cast<size_t>(row * 4 + b) * 256) + col_vec;
        uint4 res_v = reinterpret_cast<const uint4*>(streams)[base_vec];
        const uint32_t* r32 = reinterpret_cast<const uint32_t*>(&res_v);
        uint4 dst_v;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(&dst_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r32[k]));
            __nv_bfloat162 upd = __floats2bfloat162_rn(of[k].x * gain, of[k].y * gain);
            float2 uf = __bfloat1622float2(upd);
            __nv_bfloat162 sum = __floats2bfloat162_rn(rf.x + uf.x, rf.y + uf.y);
            d32[k] = *reinterpret_cast<const uint32_t*>(&sum);
        }
        reinterpret_cast<uint4*>(next_streams)[base_vec] = dst_v;
    }
}

__global__ void k_wait_reduce_bf16_hc_1cta(const uint8_t* __restrict__ send_base,
                                           const uint8_t* __restrict__ recv_base,
                                           size_t slot_stride,
                                           const __nv_bfloat16* __restrict__ streams,
                                           const __nv_bfloat16* __restrict__ injection,
                                           __nv_bfloat16* __restrict__ next_streams,
                                           uint32_t rows,
                                           const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t total_vec = rows * 256;
    for (uint32_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        uint4 c;
        c.x = add_bf16x2_in_fp32(a.x, b.x);
        c.y = add_bf16x2_in_fp32(a.y, b.y);
        c.z = add_bf16x2_in_fp32(a.z, b.z);
        c.w = add_bf16x2_in_fp32(a.w, b.w);
        hc_combine_vec8(c, i >> 8, i & 255, streams, injection, next_streams);
    }
}

__global__ void k_reduce_bf16_hc_grid(const uint8_t* __restrict__ send_base,
                                      const uint8_t* __restrict__ recv_base,
                                      size_t slot_stride,
                                      const __nv_bfloat16* __restrict__ streams,
                                      const __nv_bfloat16* __restrict__ injection,
                                      __nv_bfloat16* __restrict__ next_streams,
                                      uint32_t rows,
                                      const SyncState* __restrict__ sync) {
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_vec = rows * 256;
    for (uint32_t i = tid; i < total_vec; i += stride) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        uint4 c;
        c.x = add_bf16x2_in_fp32(a.x, b.x);
        c.y = add_bf16x2_in_fp32(a.y, b.y);
        c.z = add_bf16x2_in_fp32(a.z, b.z);
        c.w = add_bf16x2_in_fp32(a.w, b.w);
        hc_combine_vec8(c, i >> 8, i & 255, streams, injection, next_streams);
    }
}

__global__ void k_wait_reduce_fp32_hc_1cta(const uint8_t* __restrict__ send_base,
                                           const uint8_t* __restrict__ recv_base,
                                           size_t slot_stride,
                                           const __nv_bfloat16* __restrict__ streams,
                                           const __nv_bfloat16* __restrict__ injection,
                                           __nv_bfloat16* __restrict__ next_streams,
                                           uint32_t rows,
                                           const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t total_vec = rows * 256;
    for (uint32_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
        uint4 a0 = s4[2 * i], a1 = s4[2 * i + 1];
        uint4 b0 = ld_cv_u4(r4 + 2 * i), b1 = ld_cv_u4(r4 + 2 * i + 1);
        float4 af0 = *reinterpret_cast<const float4*>(&a0), af1 = *reinterpret_cast<const float4*>(&a1);
        float4 bf0 = *reinterpret_cast<const float4*>(&b0), bf1 = *reinterpret_cast<const float4*>(&b1);
        __nv_bfloat162 c0 = __floats2bfloat162_rn(af0.x + bf0.x, af0.y + bf0.y);
        __nv_bfloat162 c1 = __floats2bfloat162_rn(af0.z + bf0.z, af0.w + bf0.w);
        __nv_bfloat162 c2 = __floats2bfloat162_rn(af1.x + bf1.x, af1.y + bf1.y);
        __nv_bfloat162 c3 = __floats2bfloat162_rn(af1.z + bf1.z, af1.w + bf1.w);
        uint4 c;
        c.x = *reinterpret_cast<const uint32_t*>(&c0);
        c.y = *reinterpret_cast<const uint32_t*>(&c1);
        c.z = *reinterpret_cast<const uint32_t*>(&c2);
        c.w = *reinterpret_cast<const uint32_t*>(&c3);
        hc_combine_vec8(c, i >> 8, i & 255, streams, injection, next_streams);
    }
}

__global__ void k_reduce_fp32_hc_grid(const uint8_t* __restrict__ send_base,
                                      const uint8_t* __restrict__ recv_base,
                                      size_t slot_stride,
                                      const __nv_bfloat16* __restrict__ streams,
                                      const __nv_bfloat16* __restrict__ injection,
                                      __nv_bfloat16* __restrict__ next_streams,
                                      uint32_t rows,
                                      const SyncState* __restrict__ sync) {
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint4* s4 = reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_vec = rows * 256;
    for (uint32_t i = tid; i < total_vec; i += stride) {
        uint4 a0 = s4[2 * i], a1 = s4[2 * i + 1];
        uint4 b0 = ld_cv_u4(r4 + 2 * i), b1 = ld_cv_u4(r4 + 2 * i + 1);
        float4 af0 = *reinterpret_cast<const float4*>(&a0), af1 = *reinterpret_cast<const float4*>(&a1);
        float4 bf0 = *reinterpret_cast<const float4*>(&b0), bf1 = *reinterpret_cast<const float4*>(&b1);
        __nv_bfloat162 c0 = __floats2bfloat162_rn(af0.x + bf0.x, af0.y + bf0.y);
        __nv_bfloat162 c1 = __floats2bfloat162_rn(af0.z + bf0.z, af0.w + bf0.w);
        __nv_bfloat162 c2 = __floats2bfloat162_rn(af1.x + bf1.x, af1.y + bf1.y);
        __nv_bfloat162 c3 = __floats2bfloat162_rn(af1.z + bf1.z, af1.w + bf1.w);
        uint4 c;
        c.x = *reinterpret_cast<const uint32_t*>(&c0);
        c.y = *reinterpret_cast<const uint32_t*>(&c1);
        c.z = *reinterpret_cast<const uint32_t*>(&c2);
        c.w = *reinterpret_cast<const uint32_t*>(&c3);
        hc_combine_vec8(c, i >> 8, i & 255, streams, injection, next_streams);
    }
}

template <bool SendBF16>
__global__ void k_moe_prep_and_signal_1cta(const float* __restrict__ routed,
                                           const __nv_bfloat16* __restrict__ shared,
                                           const __nv_bfloat16* __restrict__ gate,
                                           uint8_t* __restrict__ send_base,
                                           size_t slot_stride,
                                           uint32_t rows,
                                           SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t total_vec = rows * 256;
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared);
    const float4* rt4 = reinterpret_cast<const float4*>(routed);
    for (uint32_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
        uint32_t row = i >> 8;
        float g_raw = __bfloat162float(gate[row]);
        float gain = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g_raw))));
        uint4 sv = sh4[i];
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&sv);
        float4 r0 = rt4[2 * i], r1 = rt4[2 * i + 1];
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[0]));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[1]));
        float2 sf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[2]));
        float2 sf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[3]));
        float o0 = r0.x + sf0.x * gain;
        float o1 = r0.y + sf0.y * gain;
        float o2 = r0.z + sf1.x * gain;
        float o3 = r0.w + sf1.y * gain;
        float o4 = r1.x + sf2.x * gain;
        float o5 = r1.y + sf2.y * gain;
        float o6 = r1.z + sf3.x * gain;
        float o7 = r1.w + sf3.y * gain;
        if constexpr (SendBF16) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&b0);
            u.y = *reinterpret_cast<const uint32_t*>(&b1);
            u.z = *reinterpret_cast<const uint32_t*>(&b2);
            u.w = *reinterpret_cast<const uint32_t*>(&b3);
            reinterpret_cast<uint4*>(dst)[i] = u;
        } else {
            reinterpret_cast<float4*>(dst)[2 * i] = make_float4(o0, o1, o2, o3);
            reinterpret_cast<float4*>(dst)[2 * i + 1] = make_float4(o4, o5, o6, o7);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t nbytes = rows * 2048 * (SendBF16 ? 2 : 4);
        sync->tx[slot].nbytes = nbytes;
        sync->tx[slot].flags = 0;
        sync->gpu_seq = seq;
        __threadfence_system();
        st_release_sys_u64(&sync->tx[slot].seq, seq);
    }
}

template <bool SendBF16>
__global__ void k_moe_prep_grid(const float* __restrict__ routed,
                                const __nv_bfloat16* __restrict__ shared,
                                const __nv_bfloat16* __restrict__ gate,
                                uint8_t* __restrict__ send_base,
                                size_t slot_stride,
                                uint32_t rows,
                                const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_vec = rows * 256;
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared);
    const float4* rt4 = reinterpret_cast<const float4*>(routed);
    for (uint32_t i = tid; i < total_vec; i += stride) {
        uint32_t row = i >> 8;
        float g_raw = __bfloat162float(gate[row]);
        float gain = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g_raw))));
        uint4 sv = sh4[i];
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&sv);
        float4 r0 = rt4[2 * i], r1 = rt4[2 * i + 1];
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[0]));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[1]));
        float2 sf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[2]));
        float2 sf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[3]));
        float o0 = r0.x + sf0.x * gain;
        float o1 = r0.y + sf0.y * gain;
        float o2 = r0.z + sf1.x * gain;
        float o3 = r0.w + sf1.y * gain;
        float o4 = r1.x + sf2.x * gain;
        float o5 = r1.y + sf2.y * gain;
        float o6 = r1.z + sf3.x * gain;
        float o7 = r1.w + sf3.y * gain;
        if constexpr (SendBF16) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&b0);
            u.y = *reinterpret_cast<const uint32_t*>(&b1);
            u.z = *reinterpret_cast<const uint32_t*>(&b2);
            u.w = *reinterpret_cast<const uint32_t*>(&b3);
            reinterpret_cast<uint4*>(dst)[i] = u;
        } else {
            reinterpret_cast<float4*>(dst)[2 * i] = make_float4(o0, o1, o2, o3);
            reinterpret_cast<float4*>(dst)[2 * i + 1] = make_float4(o4, o5, o6, o7);
        }
    }
}

__global__ void k_signal_only_flags(uint32_t nbytes, uint32_t flags, SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    sync->tx[slot].nbytes = nbytes;
    sync->tx[slot].flags = flags;
    sync->gpu_seq = seq;
    __threadfence_system();
    st_release_sys_u64(&sync->tx[slot].seq, seq);
}

__global__ void k_copy_and_signal_1cta_flags(const uint8_t* __restrict__ src,
                                             uint8_t* __restrict__ send_base,
                                             size_t slot_stride,
                                             uint32_t nbytes,
                                             uint32_t flags,
                                             SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;

    uint32_t nvec = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        d4[i] = s4[i];
    }
    uint32_t tail_off = nvec << 4;
    for (uint32_t i = tail_off + threadIdx.x; i < nbytes; i += blockDim.x) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sync->tx[slot].nbytes = nbytes;
        sync->tx[slot].flags = flags;
        sync->gpu_seq = seq;
        __threadfence_system();
        st_release_sys_u64(&sync->tx[slot].seq, seq);
    }
}

__global__ void k_wait_reduce_prepare_mix_1cta(const uint8_t* __restrict__ send_base,
                                               const uint8_t* __restrict__ recv_base,
                                               size_t slot_stride,
                                               __nv_bfloat16* __restrict__ act_out,
                                               __nv_bfloat16* __restrict__ inj_out,
                                               uint32_t rows,
                                               uint32_t width,
                                               const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint32_t* r32 = reinterpret_cast<const uint32_t*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t total_pairs = (rows * width) >> 1;
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sb);
    for (uint32_t p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        uint32_t a_bits = s32[p];
        uint32_t b_bits;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(b_bits) : "l"(r32 + p));
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&a_bits);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&b_bits);
        float2 af = __bfloat1622float2(a);
        float2 bf = __bfloat1622float2(b);
        float vals[2] = {__bfloat162float(__float2bfloat16_rn(af.x + bf.x)),
                         __bfloat162float(__float2bfloat16_rn(af.y + bf.y))};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t idx = (p << 1) + k;
            uint32_t row = idx / width;
            uint32_t col = idx - row * width;
            float scaled = __bfloat162float(__float2bfloat16_rn(vals[k] * 0.25f));
            if (col < 256) {
                act_out[row * 256 + col] = __float2bfloat16_rn(scaled / (1.0f + __expf(-scaled)));
            } else if (inj_out != nullptr) {
                float g = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-scaled))));
                inj_out[row * 4 + (col - 256)] = __float2bfloat16_rn(2.0f * g);
            }
        }
    }
}

__global__ void k_reduce_prepare_mix_grid(const uint8_t* __restrict__ send_base,
                                          const uint8_t* __restrict__ recv_base,
                                          size_t slot_stride,
                                          __nv_bfloat16* __restrict__ act_out,
                                          __nv_bfloat16* __restrict__ inj_out,
                                          uint32_t rows,
                                          uint32_t width,
                                          const SyncState* __restrict__ sync) {
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint32_t* r32 = reinterpret_cast<const uint32_t*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_pairs = (rows * width) >> 1;
    for (uint32_t p = tid; p < total_pairs; p += stride) {
        uint32_t a_bits = s32[p];
        uint32_t b_bits;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(b_bits) : "l"(r32 + p));
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&a_bits);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&b_bits);
        float2 af = __bfloat1622float2(a);
        float2 bf = __bfloat1622float2(b);
        float vals[2] = {__bfloat162float(__float2bfloat16_rn(af.x + bf.x)),
                         __bfloat162float(__float2bfloat16_rn(af.y + bf.y))};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t idx = (p << 1) + k;
            uint32_t row = idx / width;
            uint32_t col = idx - row * width;
            float scaled = __bfloat162float(__float2bfloat16_rn(vals[k] * 0.25f));
            if (col < 256) {
                act_out[row * 256 + col] = __float2bfloat16_rn(scaled / (1.0f + __expf(-scaled)));
            } else if (inj_out != nullptr) {
                float g = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-scaled))));
                inj_out[row * 4 + (col - 256)] = __float2bfloat16_rn(2.0f * g);
            }
        }
    }
}

// Fused softmax + top-8 + renorm for 256-expert router (1 warp = 32 threads per row).
__global__ void k_fused_router_topk8(const __nv_bfloat16* __restrict__ logits,
                                     float* __restrict__ probs_out,
                                     int32_t* __restrict__ ids_out,
                                     uint32_t rows) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;
    // Load 8 contiguous BF16 logits per lane (32 * 8 = 256 experts) via 1 uint4!
    uint4 v = reinterpret_cast<const uint4*>(logits + static_cast<size_t>(row) * 256)[lane];
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float x[8];
    float2 f0 = __bfloat1622float2(v2[0]); x[0] = f0.x; x[1] = f0.y;
    float2 f1 = __bfloat1622float2(v2[1]); x[2] = f1.x; x[3] = f1.y;
    float2 f2 = __bfloat1622float2(v2[2]); x[4] = f2.x; x[5] = f2.y;
    float2 f3 = __bfloat1622float2(v2[3]); x[6] = f3.x; x[7] = f3.y;

    float lmax = x[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) lmax = fmaxf(lmax, x[j]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = expf(x[j] - lmax);
        lsum += x[j];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    float inv_sum = 1.0f / lsum;
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] *= inv_sum;

    float top_v[8];
    int32_t top_i[8];
    int base_idx = lane * 8;
    for (int k = 0; k < 8; ++k) {
        float bv = -1.0f;
        int bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (x[j] > bv) {
                bv = x[j];
                bi = base_idx + j;
            }
        }
        // Warp reduction for global max (break ties by smaller expert ID)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        top_v[k] = bv;
        top_i[k] = bi;
        if ((bi >> 3) == lane) {
            x[bi & 7] = -1.0f;
        }
    }
    if (lane == 0) {
        float tsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tsum += top_v[k];
        float tinv = 1.0f / tsum;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            probs_out[row * 8 + k] = __bfloat162float(__float2bfloat16_rn(top_v[k] * tinv));
            ids_out[row * 8 + k] = top_i[k];
        }
    }
}

void ple_gather_u8(torch::Tensor shard_ptrs, int64_t shard_rows, torch::Tensor indices, torch::Tensor out_u8,
                   bool prefetch = false) {
    TORCH_CHECK(!shard_ptrs.is_cuda() && shard_ptrs.scalar_type() == torch::kInt64);
    TORCH_CHECK(!indices.is_cuda() && indices.scalar_type() == torch::kInt64 && indices.is_contiguous());
    TORCH_CHECK(!out_u8.is_cuda() && out_u8.scalar_type() == torch::kUInt8 && out_u8.is_contiguous());
    const int64_t* ptrs = shard_ptrs.data_ptr<int64_t>();
    const int64_t* idx = indices.data_ptr<int64_t>();
    uint8_t* dst = out_u8.data_ptr<uint8_t>();
    int64_t n = indices.numel();
    // When PLE page cache is not confirmed warm, issue deduplicated madvise(MADV_WILLNEED)
    // before touching pages so NVMe reads run in parallel instead of QD=1 serial faults.
    if (prefetch && n >= 16) {
        constexpr uintptr_t kPageMask = ~uintptr_t(4095);
        std::vector<uintptr_t> pages;
        pages.reserve(static_cast<size_t>(n) + static_cast<size_t>(n / 16));
        for (int64_t i = 0; i < n; ++i) {
            int64_t v = idx[i];
            int64_t owner = v / shard_rows;
            int64_t local = v - owner * shard_rows;
            uintptr_t addr = static_cast<uintptr_t>(ptrs[owner]) + static_cast<uintptr_t>(local) * 128u;
            uintptr_t p0 = addr & kPageMask;
            uintptr_t p1 = (addr + 127u) & kPageMask;
            pages.push_back(p0);
            if (p1 != p0) pages.push_back(p1);
        }
        std::sort(pages.begin(), pages.end());
        auto last = std::unique(pages.begin(), pages.end());
        for (auto it = pages.begin(); it != last; ++it) {
            madvise(reinterpret_cast<void*>(*it), 4096u, MADV_WILLNEED);
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        int64_t v = idx[i];
        int64_t owner = v / shard_rows;
        int64_t local = v - owner * shard_rows;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(ptrs[owner]) + local * 128;
        std::memcpy(dst + i * 128, src, 128);
    }
}

uint64_t ple_touch_pages(torch::Tensor shard_ptrs, torch::Tensor shard_bytes) {
    TORCH_CHECK(!shard_ptrs.is_cuda() && shard_ptrs.scalar_type() == torch::kInt64);
    TORCH_CHECK(!shard_bytes.is_cuda() && shard_bytes.scalar_type() == torch::kInt64);
    int64_t n_shards = shard_ptrs.numel();
    const int64_t* ptrs = shard_ptrs.data_ptr<int64_t>();
    const int64_t* sizes = shard_bytes.data_ptr<int64_t>();
    std::atomic<uint64_t> acc{0};
    auto worker = [&](int64_t start, int64_t end) {
        uint64_t local = 0;
        for (int64_t s = start; s < end; ++s) {
            const volatile uint8_t* p = reinterpret_cast<const volatile uint8_t*>(ptrs[s]);
            int64_t sz = sizes[s];
            for (int64_t off = 0; off < sz; off += 4096) {
                local += p[off];
            }
        }
        acc.fetch_add(local, std::memory_order_relaxed);
    };
    int n_threads = std::min<int>(4, static_cast<int>(n_shards));
    std::vector<std::thread> threads;
    int64_t chunk = (n_shards + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int64_t s = t * chunk;
        int64_t e = std::min(n_shards, s + chunk);
        if (s < e) threads.emplace_back(worker, s, e);
    }
    for (auto& th : threads) th.join();
    return acc.load(std::memory_order_relaxed);
}

// Fused softmax + top-8 + renorm + shared_gate extraction for padded [rows, 264] router+sgate logits.
__global__ void k_fused_router_topk8_sgate(const __nv_bfloat16* __restrict__ logits,
                                           float* __restrict__ probs_out,
                                           int32_t* __restrict__ ids_out,
                                           __nv_bfloat16* __restrict__ sgate_out,
                                           uint32_t rows,
                                           uint32_t stride_cols) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;
    const __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * stride_cols;
    uint4 v = reinterpret_cast<const uint4*>(row_ptr)[lane];
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float x[8];
    float2 f0 = __bfloat1622float2(v2[0]); x[0] = f0.x; x[1] = f0.y;
    float2 f1 = __bfloat1622float2(v2[1]); x[2] = f1.x; x[3] = f1.y;
    float2 f2 = __bfloat1622float2(v2[2]); x[4] = f2.x; x[5] = f2.y;
    float2 f3 = __bfloat1622float2(v2[3]); x[6] = f3.x; x[7] = f3.y;

    float lmax = x[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) lmax = fmaxf(lmax, x[j]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = expf(x[j] - lmax);
        lsum += x[j];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    float inv_sum = 1.0f / lsum;
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] *= inv_sum;

    float top_v[8];
    int32_t top_i[8];
    int base_idx = lane * 8;
    for (int k = 0; k < 8; ++k) {
        float bv = -1.0f;
        int bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (x[j] > bv) {
                bv = x[j];
                bi = base_idx + j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        top_v[k] = bv;
        top_i[k] = bi;
        if ((bi >> 3) == lane) {
            x[bi & 7] = -1.0f;
        }
    }
    if (lane == 0) {
        float tsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tsum += top_v[k];
        float tinv = 1.0f / tsum;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            probs_out[row * 8 + k] = __bfloat162float(__float2bfloat16_rn(top_v[k] * tinv));
            ids_out[row * 8 + k] = top_i[k];
        }
        sgate_out[row] = row_ptr[256];
    }
}

// Single-CTA, zero-atomic, 100% deterministic align_experts for 256 experts and n_pairs <= 64 (C1 & draft).
__global__ void k_fast_align_experts_256(const int32_t* __restrict__ ids,
                                         int32_t n_pairs,
                                         int32_t block_size,
                                         int32_t* __restrict__ sorted_tokens,
                                         int32_t* __restrict__ expert_ids,
                                         int32_t* __restrict__ num_post_padded) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_warp_sums[8];
    int e = threadIdx.x;
    if (e < n_pairs) {
        s_ids[e] = ids[e];
    }
    __syncthreads();

    int32_t hits[8];
    int32_t cnt = 0;
    for (int p = 0; p < n_pairs; ++p) {
        if (s_ids[p] == e) {
            if (cnt < 8) hits[cnt] = p;
            ++cnt;
        }
    }
    int32_t padded = (cnt > 0) ? (((cnt + block_size - 1) / block_size) * block_size) : 0;

    int lane = e & 31;
    int warp = e >> 5;
    int val = padded;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += up;
    }
    if (lane == 31) s_warp_sums[warp] = val;
    __syncthreads();

    if (warp == 0) {
        int ws = (lane < 8) ? s_warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) s_warp_sums[lane] = ws;
        if (lane == 7) {
            num_post_padded[0] = ws;
        }
    }
    __syncthreads();

    int warp_base = (warp > 0) ? s_warp_sums[warp - 1] : 0;
    int exc_off = warp_base + val - padded;

    if (padded > 0) {
        int n_blocks = padded / block_size;
        int blk_start = exc_off / block_size;
        for (int b = 0; b < n_blocks; ++b) {
            expert_ids[blk_start + b] = e;
        }
        if (cnt <= 8) {
            for (int k = 0; k < cnt; ++k) {
                sorted_tokens[exc_off + k] = hits[k];
            }
        } else {
            int k = 0;
            for (int p = 0; p < n_pairs; ++p) {
                if (s_ids[p] == e) {
                    sorted_tokens[exc_off + k] = p;
                    ++k;
                }
            }
        }
        for (int k = cnt; k < padded; ++k) {
            sorted_tokens[exc_off + k] = n_pairs;
        }
    }
}

template <bool ScaleBF16>
__global__ void k_ple_dequant_fp8_bf16(const uint8_t* __restrict__ u8,
                                       const void* __restrict__ scale_ptr,
                                       __nv_bfloat16* __restrict__ out,
                                       uint32_t numel) {
    float scale = ScaleBF16
        ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(scale_ptr))
        : (*reinterpret_cast<const float*>(scale_ptr));
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t nvec = numel >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(u8);
    uint2* d4 = reinterpret_cast<uint2*>(out);
    for (uint32_t i = tid; i < nvec; i += stride) {
        uint32_t packed = s4[i];
        uint8_t b0 = static_cast<uint8_t>(packed);
        uint8_t b1 = static_cast<uint8_t>(packed >> 8);
        uint8_t b2 = static_cast<uint8_t>(packed >> 16);
        uint8_t b3 = static_cast<uint8_t>(packed >> 24);
        __nv_fp8_e4m3 f0 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b0);
        __nv_fp8_e4m3 f1 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b1);
        __nv_fp8_e4m3 f2 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b2);
        __nv_fp8_e4m3 f3 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b3);
        float v0 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(f0))) * scale;
        float v1 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(f1))) * scale;
        float v2 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(f2))) * scale;
        float v3 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(f3))) * scale;
        __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 o23 = __floats2bfloat162_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&o01);
        u.y = *reinterpret_cast<const uint32_t*>(&o23);
        d4[i] = u;
    }
}

void ple_dequant_fp8_bf16(torch::Tensor u8, torch::Tensor scale, torch::Tensor out_bf16) {
    TORCH_CHECK(u8.is_cuda() && u8.is_contiguous() && u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(scale.is_cuda() && (scale.scalar_type() == torch::kFloat32 || scale.scalar_type() == torch::kBFloat16));
    TORCH_CHECK(out_bf16.is_cuda() && out_bf16.is_contiguous() && out_bf16.scalar_type() == torch::kBFloat16);
    uint32_t numel = static_cast<uint32_t>(u8.numel());
    TORCH_CHECK(out_bf16.numel() == numel && (numel % 4 == 0));
    uint32_t blocks = std::min<uint32_t>(128, ((numel >> 2) + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (scale.scalar_type() == torch::kBFloat16) {
        k_ple_dequant_fp8_bf16<true><<<blocks, 256, 0, stream>>>(
            u8.data_ptr<uint8_t>(), scale.data_ptr(),
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), numel);
    } else {
        k_ple_dequant_fp8_bf16<false><<<blocks, 256, 0, stream>>>(
            u8.data_ptr<uint8_t>(), scale.data_ptr(),
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), numel);
    }
}

// Fused RDMA BF16 reduce + HC.combine + next branch_norm_split (1-CTA for rows <= 8, capped at 512 threads).
__global__ void __launch_bounds__(512, 1)
k_wait_reduce_bf16_hc_norm_1cta(const __nv_bfloat16* __restrict__ local_x,
                                const uint8_t* __restrict__ send_base,
                                const uint8_t* __restrict__ recv_base,
                                size_t slot_stride,
                                const __nv_bfloat16* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ injection,
                                const __nv_bfloat16* __restrict__ norm_w,
                                __nv_bfloat16* __restrict__ next_streams,
                                __nv_bfloat16* __restrict__ norm0,
                                __nv_bfloat16* __restrict__ norm1,
                                uint32_t rows,
                                const SyncState* __restrict__ sync) {
    extern __shared__ uint4 s_c[];
    uint64_t seq = sync->gpu_seq;
    if (threadIdx.x == 0) {
        while (ld_acquire_sys_u64(&sync->rx_seq) < seq) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();

    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    const uint4* s4 = local_x
        ? reinterpret_cast<const uint4*>(local_x)
        : reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride);
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride);
    uint32_t total_vec = rows * 256;
    for (uint32_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        uint4 c;
        c.x = add_bf16x2_in_fp32(a.x, b.x);
        c.y = add_bf16x2_in_fp32(a.y, b.y);
        c.z = add_bf16x2_in_fp32(a.z, b.z);
        c.w = add_bf16x2_in_fp32(a.w, b.w);
        s_c[i] = c;
    }
    __syncthreads();

    uint32_t num_warps = blockDim.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t total_warps = rows * 4;
    for (uint32_t warp = threadIdx.x >> 5; warp < total_warps; warp += num_warps) {
        uint32_t row = warp >> 2;
        uint32_t br = warp & 3;
        float gain = __bfloat162float(injection[row * 4 + br]);
        const uint4* str4 = reinterpret_cast<const uint4*>(streams) + static_cast<size_t>(row * 4 + br) * 256;
        uint4* dst4 = reinterpret_cast<uint4*>(next_streams) + static_cast<size_t>(row * 4 + br) * 256;
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w) + static_cast<size_t>(br) * 256;
        uint4* nout4 = reinterpret_cast<uint4*>(br < 2 ? norm0 : norm1) + static_cast<size_t>(row * 2 + (br & 1)) * 256;

        uint4 saved[8];
        float sq = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t cv = t * 32 + lane;
            uint4 c_v = s_c[row * 256 + cv];
            const uint32_t* o32 = reinterpret_cast<const uint32_t*>(&c_v);
            uint4 res_v = str4[cv];
            const uint32_t* r32 = reinterpret_cast<const uint32_t*>(&res_v);
            uint4 next_v;
            uint32_t* d32 = reinterpret_cast<uint32_t*>(&next_v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 of = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o32[k]));
                float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r32[k]));
                __nv_bfloat162 upd = __floats2bfloat162_rn(of.x * gain, of.y * gain);
                float2 uf = __bfloat1622float2(upd);
                __nv_bfloat162 sum = __floats2bfloat162_rn(rf.x + uf.x, rf.y + uf.y);
                d32[k] = *reinterpret_cast<const uint32_t*>(&sum);
                float2 sf = __bfloat1622float2(sum);
                sq = fmaf(sf.x, sf.x, sq);
                sq = fmaf(sf.y, sf.y, sq);
            }
            dst4[cv] = next_v;
            saved[t] = next_v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        float inv = rsqrtf(sq * (1.0f / 2048.0f) + 1.0e-6f);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t cv = t * 32 + lane;
            uint4 wv = nw4[cv];
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&saved[t]);
            uint4 yv;
            uint32_t* y32 = reinterpret_cast<uint32_t*>(&yv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[k]));
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w32[k]));
                __nv_bfloat162 out2 = __floats2bfloat162_rn((xf.x * inv) * (1.0f + wf.x),
                                                            (xf.y * inv) * (1.0f + wf.y));
                y32[k] = *reinterpret_cast<const uint32_t*>(&out2);
            }
            nout4[cv] = yv;
        }
    }
}

// Grid variant (1 block of 128 threads = 4 warps per row) for rows > 8 (C8 & prefill).
__global__ void __launch_bounds__(128, 2)
k_reduce_bf16_hc_norm_grid(const __nv_bfloat16* __restrict__ local_x,
                                           const uint8_t* __restrict__ send_base,
                                           const uint8_t* __restrict__ recv_base,
                                           size_t slot_stride,
                                           const __nv_bfloat16* __restrict__ streams,
                                           const __nv_bfloat16* __restrict__ injection,
                                           const __nv_bfloat16* __restrict__ norm_w,
                                           __nv_bfloat16* __restrict__ next_streams,
                                           __nv_bfloat16* __restrict__ norm0,
                                           __nv_bfloat16* __restrict__ norm1,
                                           uint32_t rows,
                                           const SyncState* __restrict__ sync) {
    __shared__ uint4 s_c[256];
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t slot = static_cast<uint32_t>(sync->gpu_seq & kSlotMask);
    const uint4* s4 = (local_x
        ? reinterpret_cast<const uint4*>(local_x)
        : reinterpret_cast<const uint4*>(send_base + static_cast<size_t>(slot) * slot_stride))
        + static_cast<size_t>(row) * 256;
    const uint4* r4 = reinterpret_cast<const uint4*>(recv_base + static_cast<size_t>(slot) * slot_stride) + static_cast<size_t>(row) * 256;
    for (uint32_t i = threadIdx.x; i < 256; i += 128) {
        uint4 a = s4[i];
        uint4 b = ld_cv_u4(r4 + i);
        uint4 c;
        c.x = add_bf16x2_in_fp32(a.x, b.x);
        c.y = add_bf16x2_in_fp32(a.y, b.y);
        c.z = add_bf16x2_in_fp32(a.z, b.z);
        c.w = add_bf16x2_in_fp32(a.w, b.w);
        s_c[i] = c;
    }
    __syncthreads();

    uint32_t br = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    float gain = __bfloat162float(injection[row * 4 + br]);
    const uint4* str4 = reinterpret_cast<const uint4*>(streams) + static_cast<size_t>(row * 4 + br) * 256;
    uint4* dst4 = reinterpret_cast<uint4*>(next_streams) + static_cast<size_t>(row * 4 + br) * 256;
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w) + static_cast<size_t>(br) * 256;
    uint4* nout4 = reinterpret_cast<uint4*>(br < 2 ? norm0 : norm1) + static_cast<size_t>(row * 2 + (br & 1)) * 256;

    uint4 saved[8];
    float sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t cv = t * 32 + lane;
        uint4 c_v = s_c[cv];
        const uint32_t* o32 = reinterpret_cast<const uint32_t*>(&c_v);
        uint4 res_v = str4[cv];
        const uint32_t* r32 = reinterpret_cast<const uint32_t*>(&res_v);
        uint4 next_v;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(&next_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 of = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o32[k]));
            float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r32[k]));
            __nv_bfloat162 upd = __floats2bfloat162_rn(of.x * gain, of.y * gain);
            float2 uf = __bfloat1622float2(upd);
            __nv_bfloat162 sum = __floats2bfloat162_rn(rf.x + uf.x, rf.y + uf.y);
            d32[k] = *reinterpret_cast<const uint32_t*>(&sum);
            float2 sf = __bfloat1622float2(sum);
            sq = fmaf(sf.x, sf.x, sq);
            sq = fmaf(sf.y, sf.y, sq);
        }
        dst4[cv] = next_v;
        saved[t] = next_v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    float inv = rsqrtf(sq * (1.0f / 2048.0f) + 1.0e-6f);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t cv = t * 32 + lane;
        uint4 wv = nw4[cv];
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&saved[t]);
        uint4 yv;
        uint32_t* y32 = reinterpret_cast<uint32_t*>(&yv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[k]));
            float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w32[k]));
            __nv_bfloat162 out2 = __floats2bfloat162_rn((xf.x * inv) * (1.0f + wf.x),
                                                        (xf.y * inv) * (1.0f + wf.y));
            y32[k] = *reinterpret_cast<const uint32_t*>(&out2);
        }
        nout4[cv] = yv;
    }
}

// Fused top_k=8 BF16->FP32 sum + shared*sigmoid(gate) + RDMA send (1-CTA & grid variants).
template <bool SendBF16>
__global__ void k_moe_topk8_prep_and_signal_1cta(const __nv_bfloat16* __restrict__ routed_topk,
                                                 const __nv_bfloat16* __restrict__ shared,
                                                 const __nv_bfloat16* __restrict__ gate,
                                                 uint8_t* __restrict__ send_base,
                                                 size_t slot_stride,
                                                 uint32_t rows,
                                                 SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t total_vec = rows * 256;
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared);
    const uint4* rt4 = reinterpret_cast<const uint4*>(routed_topk);
    for (uint32_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
        uint32_t row = i >> 8;
        uint32_t col_vec = i & 255;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 rv = rt4[static_cast<size_t>(row * 8 + k) * 256 + col_vec];
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(&rv);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[0]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[1]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[2]));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[3]));
            r0 += f0.x; r1 += f0.y; r2 += f1.x; r3 += f1.y;
            r4 += f2.x; r5 += f2.y; r6 += f3.x; r7 += f3.y;
        }
        float g_raw = __bfloat162float(gate[row]);
        float gain = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g_raw))));
        uint4 sv = sh4[i];
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&sv);
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[0]));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[1]));
        float2 sf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[2]));
        float2 sf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[3]));
        float o0 = r0 + sf0.x * gain;
        float o1 = r1 + sf0.y * gain;
        float o2 = r2 + sf1.x * gain;
        float o3 = r3 + sf1.y * gain;
        float o4 = r4 + sf2.x * gain;
        float o5 = r5 + sf2.y * gain;
        float o6 = r6 + sf3.x * gain;
        float o7 = r7 + sf3.y * gain;
        if constexpr (SendBF16) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&b0);
            u.y = *reinterpret_cast<const uint32_t*>(&b1);
            u.z = *reinterpret_cast<const uint32_t*>(&b2);
            u.w = *reinterpret_cast<const uint32_t*>(&b3);
            reinterpret_cast<uint4*>(dst)[i] = u;
        } else {
            reinterpret_cast<float4*>(dst)[2 * i] = make_float4(o0, o1, o2, o3);
            reinterpret_cast<float4*>(dst)[2 * i + 1] = make_float4(o4, o5, o6, o7);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t nbytes = rows * 2048 * (SendBF16 ? 2 : 4);
        sync->tx[slot].nbytes = nbytes;
        sync->tx[slot].flags = 0;
        sync->gpu_seq = seq;
        __threadfence_system();
        st_release_sys_u64(&sync->tx[slot].seq, seq);
    }
}

template <bool SendBF16>
__global__ void k_moe_topk8_prep_grid(const __nv_bfloat16* __restrict__ routed_topk,
                                      const __nv_bfloat16* __restrict__ shared,
                                      const __nv_bfloat16* __restrict__ gate,
                                      uint8_t* __restrict__ send_base,
                                      size_t slot_stride,
                                      uint32_t rows,
                                      const SyncState* __restrict__ sync) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_vec = rows * 256;
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared);
    const uint4* rt4 = reinterpret_cast<const uint4*>(routed_topk);
    for (uint32_t i = tid; i < total_vec; i += stride) {
        uint32_t row = i >> 8;
        uint32_t col_vec = i & 255;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 rv = rt4[static_cast<size_t>(row * 8 + k) * 256 + col_vec];
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(&rv);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[0]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[1]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[2]));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[3]));
            r0 += f0.x; r1 += f0.y; r2 += f1.x; r3 += f1.y;
            r4 += f2.x; r5 += f2.y; r6 += f3.x; r7 += f3.y;
        }
        float g_raw = __bfloat162float(gate[row]);
        float gain = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g_raw))));
        uint4 sv = sh4[i];
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&sv);
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[0]));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[1]));
        float2 sf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[2]));
        float2 sf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[3]));
        float o0 = r0 + sf0.x * gain;
        float o1 = r1 + sf0.y * gain;
        float o2 = r2 + sf1.x * gain;
        float o3 = r3 + sf1.y * gain;
        float o4 = r4 + sf2.x * gain;
        float o5 = r5 + sf2.y * gain;
        float o6 = r6 + sf3.x * gain;
        float o7 = r7 + sf3.y * gain;
        if constexpr (SendBF16) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&b0);
            u.y = *reinterpret_cast<const uint32_t*>(&b1);
            u.z = *reinterpret_cast<const uint32_t*>(&b2);
            u.w = *reinterpret_cast<const uint32_t*>(&b3);
            reinterpret_cast<uint4*>(dst)[i] = u;
        } else {
            reinterpret_cast<float4*>(dst)[2 * i] = make_float4(o0, o1, o2, o3);
            reinterpret_cast<float4*>(dst)[2 * i + 1] = make_float4(o4, o5, o6, o7);
        }
    }
}

template <bool SendBF16>
__global__ void k_moe_topk8_prep_and_signal_grid(const __nv_bfloat16* __restrict__ routed_topk,
                                                 const __nv_bfloat16* __restrict__ shared,
                                                 const __nv_bfloat16* __restrict__ gate,
                                                 uint8_t* __restrict__ send_base,
                                                 size_t slot_stride,
                                                 uint32_t rows,
                                                 SyncState* __restrict__ sync,
                                                 uint32_t* __restrict__ arrive_dev) {
    uint64_t seq = sync->gpu_seq + 1;
    uint32_t slot = static_cast<uint32_t>(seq & kSlotMask);
    uint8_t* dst = send_base + static_cast<size_t>(slot) * slot_stride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_vec = rows * 256;
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared);
    const uint4* rt4 = reinterpret_cast<const uint4*>(routed_topk);
    for (uint32_t i = tid; i < total_vec; i += stride) {
        uint32_t row = i >> 8;
        uint32_t col_vec = i & 255;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 rv = rt4[static_cast<size_t>(row * 8 + k) * 256 + col_vec];
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(&rv);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[0]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[1]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[2]));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p32[3]));
            r0 += f0.x; r1 += f0.y; r2 += f1.x; r3 += f1.y;
            r4 += f2.x; r5 += f2.y; r6 += f3.x; r7 += f3.y;
        }
        float g_raw = __bfloat162float(gate[row]);
        float gain = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g_raw))));
        uint4 sv = sh4[i];
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&sv);
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[0]));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[1]));
        float2 sf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[2]));
        float2 sf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s32[3]));
        float o0 = r0 + sf0.x * gain;
        float o1 = r1 + sf0.y * gain;
        float o2 = r2 + sf1.x * gain;
        float o3 = r3 + sf1.y * gain;
        float o4 = r4 + sf2.x * gain;
        float o5 = r5 + sf2.y * gain;
        float o6 = r6 + sf3.x * gain;
        float o7 = r7 + sf3.y * gain;
        if constexpr (SendBF16) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&b0);
            u.y = *reinterpret_cast<const uint32_t*>(&b1);
            u.z = *reinterpret_cast<const uint32_t*>(&b2);
            u.w = *reinterpret_cast<const uint32_t*>(&b3);
            reinterpret_cast<uint4*>(dst)[i] = u;
        } else {
            reinterpret_cast<float4*>(dst)[2 * i] = make_float4(o0, o1, o2, o3);
            reinterpret_cast<float4*>(dst)[2 * i + 1] = make_float4(o4, o5, o6, o7);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t done = atomicAdd(arrive_dev, 1u) + 1u;
        if (done == gridDim.x) {
            *arrive_dev = 0u;
            uint32_t nbytes = rows * 2048 * (SendBF16 ? 2 : 4);
            sync->tx[slot].nbytes = nbytes;
            sync->tx[slot].flags = 0u;
            sync->gpu_seq = seq;
            __threadfence_system();
            st_release_sys_u64(&sync->tx[slot].seq, seq);
        }
    }
}

std::pair<torch::Tensor, torch::Tensor> fused_router_topk8(torch::Tensor logits) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(logits.size(1) == 256);
    uint32_t rows = static_cast<uint32_t>(logits.size(0));
    auto probs = torch::empty({rows, 8}, logits.options().dtype(torch::kFloat32));
    auto ids = torch::empty({rows, 8}, logits.options().dtype(torch::kInt32));
    auto stream = at::cuda::getCurrentCUDAStream();
    k_fused_router_topk8<<<rows, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        probs.data_ptr<float>(), ids.data_ptr<int32_t>(), rows);
    return {probs, ids};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_router_topk8_sgate(torch::Tensor logits) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.scalar_type() == torch::kBFloat16);
    uint32_t stride_cols = static_cast<uint32_t>(logits.size(1));
    TORCH_CHECK(stride_cols >= 264 && (stride_cols % 8 == 0));
    uint32_t rows = static_cast<uint32_t>(logits.size(0));
    auto probs = torch::empty({rows, 8}, logits.options().dtype(torch::kFloat32));
    auto ids = torch::empty({rows, 8}, logits.options().dtype(torch::kInt32));
    auto sgate = torch::empty({rows, 1}, logits.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    k_fused_router_topk8_sgate<<<rows, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        probs.data_ptr<float>(), ids.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(sgate.data_ptr()), rows, stride_cols);
    return {probs, ids, sgate};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fast_align_experts(torch::Tensor ids, int64_t block_size) {
    int32_t n_pairs = static_cast<int32_t>(ids.numel());
    TORCH_CHECK(n_pairs <= 64 && ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32);
    int64_t max_padded = ((n_pairs + 256 * (block_size - 1) + block_size - 1) / block_size) * block_size;
    auto opt = ids.options();
    auto sorted = torch::empty({max_padded}, opt);
    auto owners = torch::empty({max_padded / block_size}, opt);
    auto count = torch::empty({1}, opt);
    auto stream = at::cuda::getCurrentCUDAStream();
    k_fast_align_experts_256<<<1, 256, 0, stream>>>(
        ids.data_ptr<int32_t>(), n_pairs, static_cast<int32_t>(block_size),
        sorted.data_ptr<int32_t>(), owners.data_ptr<int32_t>(), count.data_ptr<int32_t>());
    return {sorted, owners, count};
}

class RdmaComm {
public:
    RdmaComm(int rank, const std::vector<std::string>& hca_names, int gid_index,
             size_t max_bytes, uint32_t multi_channel_threshold, int cpu_core,
             int qps_per_rail, bool use_host_reg, bool relaxed_ordering)
        : rank_(rank),
          slot_stride_((max_bytes + 4095) & ~size_t(4095)),
          multi_threshold_(multi_channel_threshold),
          cpu_core_(cpu_core),
          use_host_reg_(use_host_reg) {
        if (hca_names.empty() || qps_per_rail < 1 || hca_names.size() * qps_per_rail > kMaxChannels) {
            throw std::runtime_error("invalid hca_names / qps_per_rail configuration");
        }
        num_rails_ = static_cast<uint32_t>(hca_names.size());
        qps_per_rail_ = static_cast<uint32_t>(qps_per_rail);
        num_channels_ = num_rails_ * qps_per_rail_;
        active_channels_cfg_.store(num_channels_, std::memory_order_relaxed);
        size_t data_bytes = slot_stride_ * kSlots;
        size_t ctrl_bytes = static_cast<size_t>(kCtrlSlots) * kCtrlSlotBytes;

        auto alloc_mapped = [use_host_reg](void** host_ptr, void** dev_ptr, size_t bytes) {
            if (use_host_reg) {
                size_t aligned = (bytes + (2 * 1024 * 1024 - 1)) & ~(size_t(2 * 1024 * 1024) - 1);
                if (posix_memalign(host_ptr, 2 * 1024 * 1024, aligned) != 0) {
                    throw std::runtime_error("posix_memalign failed");
                }
                madvise(*host_ptr, aligned, MADV_HUGEPAGE);
                std::memset(*host_ptr, 0, bytes);
                cudaError_t err = cudaHostRegister(*host_ptr, bytes, cudaHostRegisterMapped);
                if (err != cudaSuccess) {
                    free(*host_ptr);
                    *host_ptr = nullptr;
                    throw std::runtime_error(std::string("cudaHostRegister failed: ") + cudaGetErrorString(err));
                }
            } else {
                cudaError_t err = cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped);
                if (err != cudaSuccess) {
                    throw std::runtime_error(std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err));
                }
                std::memset(*host_ptr, 0, bytes);
            }
            cudaError_t err = cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") + cudaGetErrorString(err));
            }
        };

        alloc_mapped(reinterpret_cast<void**>(&send_host_), reinterpret_cast<void**>(&send_dev_), data_bytes);
        alloc_mapped(reinterpret_cast<void**>(&recv_host_), reinterpret_cast<void**>(&recv_dev_), data_bytes);
        alloc_mapped(reinterpret_cast<void**>(&sync_host_), reinterpret_cast<void**>(&sync_dev_), sizeof(SyncState));
        if (cudaMalloc(&arrive_dev_, sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(arrive_dev_, 0, sizeof(uint32_t)) != cudaSuccess) {
            throw std::runtime_error("cudaMalloc arrive_dev failed");
        }

        if (posix_memalign(reinterpret_cast<void**>(&ctrl_send_buf_), 4096, ctrl_bytes) != 0 ||
            posix_memalign(reinterpret_cast<void**>(&ctrl_recv_buf_), 4096, ctrl_bytes) != 0) {
            throw std::runtime_error("posix_memalign ctrl failed");
        }
        std::memset(ctrl_send_buf_, 0, ctrl_bytes);
        std::memset(ctrl_recv_buf_, 0, ctrl_bytes);

        // Interleave channels across rails: ch 0 = rail 0 qp 0, ch 1 = rail 1 qp 0, ch 2 = rail 0 qp 1, ...
        for (uint32_t q = 0; q < qps_per_rail_; ++q) {
            for (uint32_t r = 0; r < num_rails_; ++r) {
                uint32_t ch = q * num_rails_ + r;
                Rail* share = (q == 0) ? nullptr : &data_channels_[r];
                data_channels_[ch].open(hca_names[r], gid_index, send_host_, recv_host_, data_bytes,
                                        relaxed_ordering, share);
            }
        }
        ctrl_rail_.open(hca_names[0], gid_index, ctrl_send_buf_, ctrl_recv_buf_, ctrl_bytes, relaxed_ordering);
    }

    ~RdmaComm() { close(); }

    py::bytes local_handshake() const {
        HandshakeMeta meta{};
        meta.magic = 0x47423131u;
        meta.num_channels = num_channels_;
        for (uint32_t ch = 0; ch < num_channels_; ++ch) {
            meta.data_channels[ch] = data_channels_[ch].local_meta(recv_host_);
        }
        meta.ctrl_rail = ctrl_rail_.local_meta(ctrl_recv_buf_);
        return py::bytes(reinterpret_cast<const char*>(&meta), sizeof(meta));
    }

    void connect(const std::string& peer_bytes) {
        if (peer_bytes.size() != sizeof(HandshakeMeta)) {
            throw std::runtime_error("invalid handshake size");
        }
        HandshakeMeta peer{};
        std::memcpy(&peer, peer_bytes.data(), sizeof(peer));
        if (peer.magic != 0x47423131u || peer.num_channels != num_channels_) {
            throw std::runtime_error("mismatched peer handshake");
        }
        for (uint32_t ch = 0; ch < num_channels_; ++ch) {
            data_channels_[ch].connect(peer.data_channels[ch]);
        }
        ctrl_rail_.connect(peer.ctrl_rail);
        running_.store(true, std::memory_order_release);
        proxy_thread_ = std::thread([this]() { proxy_loop(); });
    }

    void set_dual_rail_threshold(uint32_t bytes) {
        multi_threshold_.store(bytes, std::memory_order_relaxed);
    }

    void set_active_channels(uint32_t n) {
        if (n < 1 || n > num_channels_) throw std::runtime_error("invalid active_channels");
        active_channels_cfg_.store(n, std::memory_order_relaxed);
    }

    void close() {
        if (running_.exchange(false, std::memory_order_acq_rel)) {
            if (proxy_thread_.joinable()) proxy_thread_.join();
        }
        // Close non-owning channels first, then owning channels
        for (int ch = static_cast<int>(num_channels_) - 1; ch >= 0; --ch) {
            data_channels_[ch].close();
        }
        ctrl_rail_.close();
        auto free_mapped = [this](void* ptr) {
            if (!ptr) return;
            if (use_host_reg_) {
                cudaHostUnregister(ptr);
                free(ptr);
            } else {
                cudaFreeHost(ptr);
            }
        };
        free_mapped(send_host_); send_host_ = send_dev_ = nullptr;
        free_mapped(recv_host_); recv_host_ = recv_dev_ = nullptr;
        free_mapped(sync_host_); sync_host_ = sync_dev_ = nullptr;
        if (arrive_dev_) { cudaFree(arrive_dev_); arrive_dev_ = nullptr; }
        if (ctrl_send_buf_) { free(ctrl_send_buf_); ctrl_send_buf_ = nullptr; }
        if (ctrl_recv_buf_) { free(ctrl_recv_buf_); ctrl_recv_buf_ = nullptr; }
    }

    void all_reduce_bf16(torch::Tensor x, torch::Tensor out) {
        TORCH_CHECK(x.is_cuda() && out.is_cuda() && x.is_contiguous() && out.is_contiguous());
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16);
        uint32_t numel = static_cast<uint32_t>(x.numel());
        uint32_t nbytes = numel * 2;
        TORCH_CHECK(nbytes <= slot_stride_ && (numel % 8 == 0));
        auto stream = at::cuda::getCurrentCUDAStream();
        if (nbytes <= 40960) {
            k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_wait_reduce_bf16_1cta<<<1, 512, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), numel, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_reduce_bf16_grid<<<blocks, 256, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), numel, sync_dev_);
        }
    }

    void all_reduce_fp32_to_bf16(torch::Tensor x, torch::Tensor out) {
        TORCH_CHECK(x.is_cuda() && out.is_cuda() && x.is_contiguous() && out.is_contiguous());
        TORCH_CHECK(x.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kBFloat16);
        uint32_t numel = static_cast<uint32_t>(x.numel());
        uint32_t nbytes = numel * 4;
        TORCH_CHECK(nbytes <= slot_stride_ && (numel % 4 == 0));
        auto stream = at::cuda::getCurrentCUDAStream();
        if (nbytes <= 40960) {
            k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_wait_reduce_fp32_to_bf16_1cta<<<1, 512, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), numel, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_reduce_fp32_to_bf16_grid<<<blocks, 256, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), numel, sync_dev_);
        }
    }

    void all_reduce_bf16_hc_combine(torch::Tensor x, torch::Tensor streams,
                                    torch::Tensor injection, torch::Tensor out_streams) {
        TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
        uint32_t rows = static_cast<uint32_t>(x.size(0));
        TORCH_CHECK(x.size(1) == 2048);
        uint32_t nbytes = rows * 2048 * 2;
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (nbytes <= 40960) {
            k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_wait_reduce_bf16_hc_1cta<<<1, 512, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                rows, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_reduce_bf16_hc_grid<<<blocks, 256, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                rows, sync_dev_);
        }
    }

    void all_reduce_bf16_hc_combine_norm(torch::Tensor x, torch::Tensor streams,
                                         torch::Tensor injection, torch::Tensor norm_w,
                                         torch::Tensor out_streams, torch::Tensor out_norm0,
                                         torch::Tensor out_norm1) {
        TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
        uint32_t rows = static_cast<uint32_t>(x.size(0));
        TORCH_CHECK(x.size(1) == 2048);
        uint32_t nbytes = rows * 2048 * 2;
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (rows <= 8) {
            uint32_t threads = std::min<uint32_t>(512, rows * 128);
            k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_wait_reduce_bf16_hc_norm_1cta<<<1, threads, rows * 4096, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm0.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm1.data_ptr()),
                rows, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_and_signal_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_, arrive_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_reduce_bf16_hc_norm_grid<<<rows, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm0.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm1.data_ptr()),
                rows, sync_dev_);
        }
    }

    void all_reduce_moe_topk8_hc_combine(torch::Tensor routed_topk_bf16, torch::Tensor shared_bf16,
                                         torch::Tensor gate_bf16, torch::Tensor streams,
                                         torch::Tensor injection, torch::Tensor out_streams,
                                         bool send_bf16) {
        TORCH_CHECK(routed_topk_bf16.is_cuda() && routed_topk_bf16.is_contiguous() && routed_topk_bf16.scalar_type() == torch::kBFloat16);
        TORCH_CHECK(shared_bf16.is_cuda() && shared_bf16.is_contiguous() && shared_bf16.scalar_type() == torch::kBFloat16);
        uint32_t rows = static_cast<uint32_t>(shared_bf16.size(0));
        TORCH_CHECK(routed_topk_bf16.size(0) == rows * 8 && routed_topk_bf16.size(1) == 2048);
        uint32_t nbytes = rows * 2048 * (send_bf16 ? 2 : 4);
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (send_bf16) {
            if (nbytes <= 40960) {
                k_moe_topk8_prep_and_signal_1cta<true><<<1, 512, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(routed_topk_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_wait_reduce_bf16_hc_1cta<<<1, 512, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            } else {
                uint32_t blocks = std::min<uint32_t>(64, (rows * 256 + 255) / 256);
                k_moe_topk8_prep_and_signal_grid<true><<<blocks, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(routed_topk_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_, arrive_dev_);
                k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
                k_reduce_bf16_hc_grid<<<blocks, 256, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            }
        } else {
            if (nbytes <= 40960) {
                k_moe_topk8_prep_and_signal_1cta<false><<<1, 512, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(routed_topk_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_wait_reduce_fp32_hc_1cta<<<1, 512, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            } else {
                uint32_t blocks = std::min<uint32_t>(64, (rows * 256 + 255) / 256);
                k_moe_topk8_prep_grid<false><<<blocks, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(routed_topk_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
                k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
                k_reduce_fp32_hc_grid<<<blocks, 256, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            }
        }
    }

    void all_reduce_moe_topk8_hc_combine_norm(torch::Tensor routed_topk_bf16, torch::Tensor shared_bf16,
                                              torch::Tensor gate_bf16, torch::Tensor streams,
                                              torch::Tensor injection, torch::Tensor norm_w,
                                              torch::Tensor out_streams, torch::Tensor out_norm0,
                                              torch::Tensor out_norm1) {
        TORCH_CHECK(routed_topk_bf16.is_cuda() && routed_topk_bf16.is_contiguous() && routed_topk_bf16.scalar_type() == torch::kBFloat16);
        TORCH_CHECK(shared_bf16.is_cuda() && shared_bf16.is_contiguous() && shared_bf16.scalar_type() == torch::kBFloat16);
        uint32_t rows = static_cast<uint32_t>(shared_bf16.size(0));
        TORCH_CHECK(routed_topk_bf16.size(0) == rows * 8 && routed_topk_bf16.size(1) == 2048);
        uint32_t nbytes = rows * 2048 * 2;
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (rows <= 8) {
            uint32_t threads = std::min<uint32_t>(512, rows * 128);
            k_moe_topk8_prep_and_signal_1cta<true><<<1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(routed_topk_bf16.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                send_dev_, slot_stride_, rows, sync_dev_);
            k_wait_reduce_bf16_hc_norm_1cta<<<1, threads, rows * 4096, stream>>>(
                nullptr,
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm0.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm1.data_ptr()),
                rows, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, (rows * 256 + 255) / 256);
            k_moe_topk8_prep_and_signal_grid<true><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(routed_topk_bf16.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                send_dev_, slot_stride_, rows, sync_dev_, arrive_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_reduce_bf16_hc_norm_grid<<<rows, 128, 0, stream>>>(
                nullptr,
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm0.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out_norm1.data_ptr()),
                rows, sync_dev_);
        }
    }

    void all_reduce_moe_hc_combine(torch::Tensor routed_fp32, torch::Tensor shared_bf16,
                                   torch::Tensor gate_bf16, torch::Tensor streams,
                                   torch::Tensor injection, torch::Tensor out_streams,
                                   bool send_bf16) {
        TORCH_CHECK(routed_fp32.is_cuda() && routed_fp32.is_contiguous() && routed_fp32.scalar_type() == torch::kFloat32);
        TORCH_CHECK(shared_bf16.is_cuda() && shared_bf16.is_contiguous() && shared_bf16.scalar_type() == torch::kBFloat16);
        uint32_t rows = static_cast<uint32_t>(routed_fp32.size(0));
        TORCH_CHECK(routed_fp32.size(1) == 2048);
        uint32_t nbytes = rows * 2048 * (send_bf16 ? 2 : 4);
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (send_bf16) {
            if (nbytes <= 40960) {
                k_moe_prep_and_signal_1cta<true><<<1, 512, 0, stream>>>(
                    routed_fp32.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_wait_reduce_bf16_hc_1cta<<<1, 512, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            } else {
                uint32_t blocks = std::min<uint32_t>(64, (rows * 256 + 255) / 256);
                k_moe_prep_grid<true><<<blocks, 256, 0, stream>>>(
                    routed_fp32.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
                k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
                k_reduce_bf16_hc_grid<<<blocks, 256, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            }
        } else {
            if (nbytes <= 40960) {
                k_moe_prep_and_signal_1cta<false><<<1, 512, 0, stream>>>(
                    routed_fp32.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_wait_reduce_fp32_hc_1cta<<<1, 512, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            } else {
                uint32_t blocks = std::min<uint32_t>(64, (rows * 256 + 255) / 256);
                k_moe_prep_grid<false><<<blocks, 256, 0, stream>>>(
                    routed_fp32.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(shared_bf16.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(gate_bf16.data_ptr()),
                    send_dev_, slot_stride_, rows, sync_dev_);
                k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
                k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
                k_reduce_fp32_hc_grid<<<blocks, 256, 0, stream>>>(
                    send_dev_, recv_dev_, slot_stride_,
                    reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(injection.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out_streams.data_ptr()),
                    rows, sync_dev_);
            }
        }
    }

    void all_reduce_bf16_prepare_mix(torch::Tensor low_partial, torch::Tensor act_out, torch::Tensor inj_out) {
        TORCH_CHECK(low_partial.is_cuda() && low_partial.is_contiguous() && low_partial.scalar_type() == torch::kBFloat16);
        uint32_t rows = static_cast<uint32_t>(low_partial.size(0));
        uint32_t width = static_cast<uint32_t>(low_partial.size(1));
        TORCH_CHECK(width == 260 || width == 256);
        uint32_t nbytes = rows * width * 2;
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        __nv_bfloat16* inj_ptr = (width == 260) ? reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()) : nullptr;
        if (nbytes <= 40960) {
            k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(low_partial.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_wait_reduce_prepare_mix_1cta<<<1, 512, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<__nv_bfloat16*>(act_out.data_ptr()), inj_ptr, rows, width, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_and_signal_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(low_partial.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_, arrive_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            uint32_t rblocks = std::min<uint32_t>(64, ((rows * width / 2) + 255) / 256);
            k_reduce_prepare_mix_grid<<<rblocks, 256, 0, stream>>>(
                send_dev_, recv_dev_, slot_stride_,
                reinterpret_cast<__nv_bfloat16*>(act_out.data_ptr()), inj_ptr, rows, width, sync_dev_);
        }
    }

    void send_to_peer(torch::Tensor x) {
        TORCH_CHECK(x.is_cuda() && x.is_contiguous());
        uint32_t nbytes = static_cast<uint32_t>(x.numel() * x.element_size());
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (nbytes <= 40960) {
            k_copy_and_signal_1cta_flags<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, 1u, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_signal_only_flags<<<1, 1, 0, stream>>>(nbytes, 1u, sync_dev_);
        }
    }

    void recv_from_peer(torch::Tensor dst) {
        TORCH_CHECK(dst.is_cuda() && dst.is_contiguous());
        uint32_t nbytes = static_cast<uint32_t>(dst.numel() * dst.element_size());
        TORCH_CHECK(nbytes <= slot_stride_);
        auto stream = at::cuda::getCurrentCUDAStream();
        k_signal_only_flags<<<1, 1, 0, stream>>>(nbytes, 2u, sync_dev_);
        if (nbytes <= 40960) {
            k_wait_copy_peer_1cta<<<1, 512, 0, stream>>>(
                recv_dev_, slot_stride_, reinterpret_cast<uint8_t*>(dst.data_ptr()), nbytes, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_copy_peer_grid<<<blocks, 256, 0, stream>>>(
                recv_dev_, slot_stride_, reinterpret_cast<uint8_t*>(dst.data_ptr()), nbytes, sync_dev_);
        }
    }

    void exchange_peer(torch::Tensor x, torch::Tensor peer_out) {
        TORCH_CHECK(x.is_cuda() && peer_out.is_cuda() && x.is_contiguous() && peer_out.is_contiguous());
        uint32_t nbytes = static_cast<uint32_t>(x.numel() * x.element_size());
        TORCH_CHECK(nbytes <= slot_stride_ && nbytes == static_cast<uint32_t>(peer_out.numel() * peer_out.element_size()));
        auto stream = at::cuda::getCurrentCUDAStream();
        if (nbytes <= 40960) {
            k_copy_and_signal_1cta<<<1, 512, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_wait_copy_peer_1cta<<<1, 512, 0, stream>>>(
                recv_dev_, slot_stride_, reinterpret_cast<uint8_t*>(peer_out.data_ptr()), nbytes, sync_dev_);
        } else {
            uint32_t blocks = std::min<uint32_t>(64, ((nbytes >> 4) + 255) / 256);
            k_copy_grid<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.data_ptr()), send_dev_, slot_stride_, nbytes, sync_dev_);
            k_signal_only<<<1, 1, 0, stream>>>(nbytes, sync_dev_);
            k_wait_only<<<1, 1, 0, stream>>>(sync_dev_);
            k_copy_peer_grid<<<blocks, 256, 0, stream>>>(
                recv_dev_, slot_stride_, reinterpret_cast<uint8_t*>(peer_out.data_ptr()), nbytes, sync_dev_);
        }
    }

    void ctrl_send(const std::string& data) {
        if (data.size() > kCtrlSlotBytes) {
            throw std::runtime_error("ctrl message exceeds slot size");
        }
        uint32_t slot = static_cast<uint32_t>(ctrl_tx_seq_ & kCtrlSlotMask);
        size_t off = static_cast<size_t>(slot) * kCtrlSlotBytes;
        if (!data.empty()) {
            std::memcpy(ctrl_send_buf_ + off, data.data(), data.size());
        }
        uint32_t imm = (slot << 24) | static_cast<uint32_t>(data.size());
        ctrl_rail_.post_write_imm(reinterpret_cast<uint64_t>(ctrl_send_buf_ + off),
                                  off, static_cast<uint32_t>(data.size()), imm);
        ++ctrl_tx_seq_;
    }

    py::bytes ctrl_recv() {
        ibv_wc wc{};
        uint64_t spins = 0;
        {
            py::gil_scoped_release release;
            while (true) {
                int n = ibv_poll_cq(ctrl_rail_.rcq, 1, &wc);
                if (n > 0) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        throw std::runtime_error("ctrl RDMA RQ error status=" + std::to_string(wc.status));
                    }
                    --ctrl_rail_.rq_posted;
                    if (ctrl_rail_.rq_posted <= kRqDepth - 32) {
                        ctrl_rail_.replenish_rq(kRqDepth);
                    }
                    break;
                }
                if (++spins > 2000000) {
                    timespec ts{0, 50000};
                    nanosleep(&ts, nullptr);
                }
            }
        }
        uint32_t imm = ntohl(wc.imm_data);
        uint32_t slot = (imm >> 24) & 0xFFu;
        uint32_t len = imm & 0x00FFFFFFu;
        size_t off = static_cast<size_t>(slot) * kCtrlSlotBytes;
        return py::bytes(reinterpret_cast<const char*>(ctrl_recv_buf_ + off), len);
    }

private:
    void proxy_loop() {
        if (cpu_core_ >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu_core_, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }

        uint64_t expected_seq = 1;
        uint64_t idle_spins = 0;
        auto* tx_ptr = sync_host_->tx;
        auto* rx_seq_ptr = reinterpret_cast<std::atomic<uint64_t>*>(&sync_host_->rx_seq);

        while (running_.load(std::memory_order_relaxed)) {
            uint32_t slot = static_cast<uint32_t>(expected_seq & kSlotMask);
            auto* slot_seq_ptr = reinterpret_cast<std::atomic<uint64_t>*>(&tx_ptr[slot].seq);
            if (slot_seq_ptr->load(std::memory_order_acquire) < expected_seq) {
                if (++idle_spins > 5000000) {
                    timespec ts{0, 50000};
                    nanosleep(&ts, nullptr);
                }
                continue;
            }
            idle_spins = 0;
            uint32_t nbytes = tx_ptr[slot].nbytes;
            uint32_t flags = tx_ptr[slot].flags; // 0=both, 1=send-only, 2=recv-only
            size_t slot_off = static_cast<size_t>(slot) * slot_stride_;
            uint64_t local_base = reinterpret_cast<uint64_t>(send_host_ + slot_off);
            uint32_t thresh = multi_threshold_.load(std::memory_order_relaxed);
            uint32_t cfg_ch = std::min(active_channels_cfg_.load(std::memory_order_relaxed), num_channels_);
            uint32_t active_ch = (nbytes >= thresh && nbytes >= cfg_ch * 64u) ? cfg_ch : 1u;

            uint32_t actual_ch = 1;
            if (active_ch == 1) {
                if (flags != 2u) {
                    data_channels_[0].post_write_imm(local_base, slot_off, nbytes, static_cast<uint32_t>(expected_seq));
                }
            } else {
                uint32_t chunk = (((nbytes + active_ch - 1) / active_ch) + 63u) & ~63u;
                uint32_t off = 0;
                actual_ch = 0;
                for (uint32_t ch = 0; ch < active_ch && off < nbytes; ++ch) {
                    uint32_t len = (ch + 1 == active_ch) ? (nbytes - off) : std::min(chunk, nbytes - off);
                    if (flags != 2u) {
                        data_channels_[ch].post_write_imm(local_base + off, slot_off + off, len,
                                                          static_cast<uint32_t>(expected_seq));
                    }
                    off += len;
                    ++actual_ch;
                }
            }

            if (flags != 1u) {
                while (true) {
                    bool done = true;
                    for (uint32_t ch = 0; ch < actual_ch; ++ch) {
                        if (data_channels_[ch].rx_seen < expected_seq) {
                            ibv_wc wc[4];
                            int n = ibv_poll_cq(data_channels_[ch].rcq, 4, wc);
                            for (int i = 0; i < n; ++i) {
                                if (wc[i].status != IBV_WC_SUCCESS) {
                                    fprintf(stderr, "RDMA data RQ error ch=%u status=%d\n", ch, wc[i].status);
                                    return;
                                }
                                --data_channels_[ch].rq_posted;
                                uint32_t imm = ntohl(wc[i].imm_data);
                                int32_t delta = static_cast<int32_t>(imm - static_cast<uint32_t>(expected_seq));
                                uint64_t s = static_cast<uint64_t>(static_cast<int64_t>(expected_seq) + delta);
                                if (s > data_channels_[ch].rx_seen) data_channels_[ch].rx_seen = s;
                            }
                            if (data_channels_[ch].rq_posted <= kRqDepth - 64) {
                                data_channels_[ch].replenish_rq(kRqDepth);
                            }
                            if (data_channels_[ch].rx_seen < expected_seq) done = false;
                        }
                    }
                    if (done) break;
                    if (!running_.load(std::memory_order_relaxed)) return;
                }
            }

            rx_seq_ptr->store(expected_seq, std::memory_order_release);
            ++expected_seq;
        }
    }

    int rank_;
    uint32_t num_rails_ = 0;
    uint32_t qps_per_rail_ = 1;
    uint32_t num_channels_ = 0;
    size_t slot_stride_;
    std::atomic<uint32_t> multi_threshold_;
    std::atomic<uint32_t> active_channels_cfg_{kMaxChannels};
    int cpu_core_;
    bool use_host_reg_;

    uint8_t* send_host_ = nullptr;
    uint8_t* send_dev_ = nullptr;
    uint8_t* recv_host_ = nullptr;
    uint8_t* recv_dev_ = nullptr;
    SyncState* sync_host_ = nullptr;
    SyncState* sync_dev_ = nullptr;
    uint32_t* arrive_dev_ = nullptr;

    uint8_t* ctrl_send_buf_ = nullptr;
    uint8_t* ctrl_recv_buf_ = nullptr;
    uint64_t ctrl_tx_seq_ = 0;

    Rail data_channels_[kMaxChannels];
    Rail ctrl_rail_;

    std::atomic<bool> running_{false};
    std::thread proxy_thread_;
};

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<RdmaComm>(m, "RdmaComm")
        .def(py::init<int, const std::vector<std::string>&, int, size_t, uint32_t, int, int, bool, bool>(),
             py::arg("rank"), py::arg("hca_names"), py::arg("gid_index") = 3,
             py::arg("max_bytes") = 4 * 1024 * 1024,
             py::arg("dual_rail_threshold") = 4096,
             py::arg("cpu_core") = 19,
             py::arg("qps_per_rail") = 2,
             py::arg("use_host_reg") = true,
             py::arg("relaxed_ordering") = true)
        .def("local_handshake", &RdmaComm::local_handshake)
        .def("connect", &RdmaComm::connect)
        .def("set_dual_rail_threshold", &RdmaComm::set_dual_rail_threshold)
        .def("set_active_channels", &RdmaComm::set_active_channels)
        .def("close", &RdmaComm::close)
        .def("all_reduce_bf16", &RdmaComm::all_reduce_bf16)
        .def("all_reduce_fp32_to_bf16", &RdmaComm::all_reduce_fp32_to_bf16)
        .def("all_reduce_bf16_hc_combine", &RdmaComm::all_reduce_bf16_hc_combine)
        .def("all_reduce_bf16_hc_combine_norm", &RdmaComm::all_reduce_bf16_hc_combine_norm)
        .def("all_reduce_moe_hc_combine", &RdmaComm::all_reduce_moe_hc_combine)
        .def("all_reduce_moe_topk8_hc_combine", &RdmaComm::all_reduce_moe_topk8_hc_combine)
        .def("all_reduce_moe_topk8_hc_combine_norm", &RdmaComm::all_reduce_moe_topk8_hc_combine_norm)
        .def("all_reduce_bf16_prepare_mix", &RdmaComm::all_reduce_bf16_prepare_mix)
        .def("send_to_peer", &RdmaComm::send_to_peer)
        .def("recv_from_peer", &RdmaComm::recv_from_peer)
        .def("exchange_peer", &RdmaComm::exchange_peer)
        .def("ctrl_send", &RdmaComm::ctrl_send)
        .def("ctrl_recv", &RdmaComm::ctrl_recv);
    m.def("ple_gather_u8", &ple_gather_u8,
          py::arg("shard_ptrs"), py::arg("shard_rows"), py::arg("indices"), py::arg("out_u8"),
          py::arg("prefetch") = false);
    m.def("ple_touch_pages", &ple_touch_pages);
    m.def("ple_dequant_fp8_bf16", &ple_dequant_fp8_bf16);
    m.def("fused_router_topk8", &fused_router_topk8);
    m.def("fused_router_topk8_sgate", &fused_router_topk8_sgate);
    m.def("fast_align_experts", &fast_align_experts);
}
