/* SPDX-License-Identifier: Apache-2.0
 *
 * Native C11 + OpenMP (-O3 -march=native -fopenmp) Qwen2.5 GGUF Q8_0 CPU inference baseline
 * for apples-to-apples benchmarking against rattle-llm.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GGUF_MAGIC 0x46554747u
#define GGML_TYPE_F32 0u
#define GGML_TYPE_F16 1u
#define GGML_TYPE_Q8_0 8u

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t rel_offset;
    const uint8_t *ptr;
} TensorInfo;

typedef struct {
    uint32_t dim, inter, n_layers, n_heads, n_kv_heads, head_dim, kv_dim, vocab_size;
    float rope_theta, rms_eps;
    const uint8_t *token_embd, *output_norm, *output;
    uint32_t token_embd_type, output_type;
    struct {
        const uint8_t *attn_norm, *attn_q, *attn_q_bias, *attn_k, *attn_k_bias;
        const uint8_t *attn_v, *attn_v_bias, *attn_output, *ffn_norm;
        const uint8_t *ffn_gate, *ffn_up, *ffn_down;
    } layers[128];
} Qwen2Model;

static float f16_lut[65536];

static float f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 113;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant ? (0x00400000u | (mant << 13)) : 0u);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void init_f16_lut(void) {
    for (uint32_t h = 0; h < 65536; h++) {
        f16_lut[h] = f16_to_f32_scalar((uint16_t)h);
    }
}

static uint32_t rd_u32(const uint8_t *b, size_t *off) {
    uint32_t v; memcpy(&v, b + *off, 4); *off += 4; return v;
}
static uint64_t rd_u64(const uint8_t *b, size_t *off) {
    uint64_t v; memcpy(&v, b + *off, 8); *off += 8; return v;
}
static float rd_f32(const uint8_t *b, size_t *off) {
    float v; memcpy(&v, b + *off, 4); *off += 4; return v;
}

static void skip_val(const uint8_t *b, size_t *off, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: *off += 1; break;
        case 2: case 3: *off += 2; break;
        case 4: case 5: case 6: *off += 4; break;
        case 10: case 11: case 12: *off += 8; break;
        case 8: { uint64_t n = rd_u64(b, off); *off += (size_t)n; break; }
        case 9: {
            uint32_t et = rd_u32(b, off);
            uint64_t n = rd_u64(b, off);
            for (uint64_t i = 0; i < n; i++) skip_val(b, off, et);
            break;
        }
        default: fprintf(stderr, "ERR: unknown GGUF value type %u\n", vt); exit(2);
    }
}

static const TensorInfo *find_tensor(const TensorInfo *ts, uint64_t n, const char *name) {
    for (uint64_t i = 0; i < n; i++) {
        if (strcmp(ts[i].name, name) == 0) return &ts[i];
    }
    return NULL;
}

static void load_model(const uint8_t *buf, size_t fsize, Qwen2Model *m) {
    memset(m, 0, sizeof(*m));
    m->rope_theta = 1000000.0f;
    m->rms_eps = 1e-6f;
    size_t off = 0;
    if (fsize < 24 || rd_u32(buf, &off) != GGUF_MAGIC || rd_u32(buf, &off) != 3) {
        fprintf(stderr, "ERR: invalid GGUF v3 header\n"); exit(2);
    }
    uint64_t n_tensors = rd_u64(buf, &off);
    uint64_t n_kv = rd_u64(buf, &off);
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t kl = rd_u64(buf, &off);
        const char *kp = (const char *)(buf + off);
        off += (size_t)kl;
        uint32_t vt = rd_u32(buf, &off);
        if (kl == 17 && memcmp(kp, "general.alignment", 17) == 0 && vt == 4) alignment = rd_u32(buf, &off);
        else if (kl == 17 && memcmp(kp, "qwen2.block_count", 17) == 0 && vt == 4) m->n_layers = rd_u32(buf, &off);
        else if (kl == 22 && memcmp(kp, "qwen2.embedding_length", 22) == 0 && vt == 4) m->dim = rd_u32(buf, &off);
        else if (kl == 25 && memcmp(kp, "qwen2.feed_forward_length", 25) == 0 && vt == 4) m->inter = rd_u32(buf, &off);
        else if (kl == 26 && memcmp(kp, "qwen2.attention.head_count", 26) == 0 && vt == 4) m->n_heads = rd_u32(buf, &off);
        else if (kl == 29 && memcmp(kp, "qwen2.attention.head_count_kv", 29) == 0 && vt == 4) m->n_kv_heads = rd_u32(buf, &off);
        else if (kl == 38 && memcmp(kp, "qwen2.attention.layer_norm_rms_epsilon", 38) == 0 && vt == 6) m->rms_eps = rd_f32(buf, &off);
        else if (kl == 20 && memcmp(kp, "qwen2.rope.freq_base", 20) == 0 && vt == 6) m->rope_theta = rd_f32(buf, &off);
        else if (kl == 21 && memcmp(kp, "tokenizer.ggml.tokens", 21) == 0 && vt == 9) {
            uint32_t et = rd_u32(buf, &off);
            uint64_t cnt = rd_u64(buf, &off);
            m->vocab_size = (uint32_t)cnt;
            for (uint64_t j = 0; j < cnt; j++) skip_val(buf, &off, et);
        } else {
            skip_val(buf, &off, vt);
        }
    }

    TensorInfo *ts = (TensorInfo *)calloc((size_t)n_tensors, sizeof(TensorInfo));
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = rd_u64(buf, &off);
        ts[i].name = (char *)malloc((size_t)nl + 1);
        memcpy(ts[i].name, buf + off, (size_t)nl);
        ts[i].name[nl] = '\0';
        off += (size_t)nl;
        ts[i].n_dims = rd_u32(buf, &off);
        for (uint32_t d = 0; d < ts[i].n_dims; d++) ts[i].dims[d] = rd_u64(buf, &off);
        ts[i].ggml_type = rd_u32(buf, &off);
        ts[i].rel_offset = rd_u64(buf, &off);
    }
    size_t data_off = ((off + (size_t)alignment - 1) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) ts[i].ptr = buf + data_off + (size_t)ts[i].rel_offset;

    m->head_dim = m->dim / m->n_heads;
    m->kv_dim = m->n_kv_heads * m->head_dim;

    const TensorInfo *te = find_tensor(ts, n_tensors, "token_embd.weight");
    const TensorInfo *on = find_tensor(ts, n_tensors, "output_norm.weight");
    const TensorInfo *ow = find_tensor(ts, n_tensors, "output.weight");
    if (!ow) ow = te;
    m->token_embd = te->ptr; m->token_embd_type = te->ggml_type;
    m->output_norm = on->ptr;
    m->output = ow->ptr; m->output_type = ow->ggml_type;

    char name[96];
    for (uint32_t l = 0; l < m->n_layers; l++) {
        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l); m->layers[l].attn_norm = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l); m->layers[l].attn_q = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.attn_q.bias", l); const TensorInfo *tqb = find_tensor(ts, n_tensors, name); m->layers[l].attn_q_bias = tqb ? tqb->ptr : NULL;
        snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l); m->layers[l].attn_k = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.attn_k.bias", l); const TensorInfo *tkb = find_tensor(ts, n_tensors, name); m->layers[l].attn_k_bias = tkb ? tkb->ptr : NULL;
        snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l); m->layers[l].attn_v = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.attn_v.bias", l); const TensorInfo *tvb = find_tensor(ts, n_tensors, name); m->layers[l].attn_v_bias = tvb ? tvb->ptr : NULL;
        snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l); m->layers[l].attn_output = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l); m->layers[l].ffn_norm = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l); m->layers[l].ffn_gate = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l); m->layers[l].ffn_up = find_tensor(ts, n_tensors, name)->ptr;
        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l); m->layers[l].ffn_down = find_tensor(ts, n_tensors, name)->ptr;
    }
    for (uint64_t i = 0; i < n_tensors; i++) free(ts[i].name);
    free(ts);
}

static void quantize_q8_0(const float *x, uint32_t n, float *scales, int8_t *quants) {
    uint32_t nb = n / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        scales[b] = d;
        int8_t *qb = quants + b * 32;
        for (int j = 0; j < 32; j++) {
            int v = (int)nearbyintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qb[j] = (int8_t)v;
        }
    }
}

static void matmul_q8_q8(const uint8_t *W, uint32_t n_rows, uint32_t n_cols,
                         const float *xs, const int8_t *xq, float *out, int threads) {
    uint32_t nb = n_cols / 32;
    size_t row_bytes = (size_t)nb * 34;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && n_rows >= 64)
    for (uint32_t r = 0; r < n_rows; r++) {
        const uint8_t *row = W + (size_t)r * row_bytes;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = row + (size_t)b * 34;
            uint16_t h; memcpy(&h, blk, 2);
            float sw = f16_lut[h];
            const int8_t *wq = (const int8_t *)(blk + 2);
            const int8_t *xb = xq + b * 32;
            int32_t isum = 0;
            for (int j = 0; j < 32; j++) isum += (int32_t)wq[j] * (int32_t)xb[j];
            acc += (sw * xs[b]) * (float)isum;
        }
        out[r] = acc;
    }
}

static void matmul_q8_f32(const uint8_t *W, uint32_t n_rows, uint32_t n_cols,
                          const float *x, float *out, int threads) {
    uint32_t nb = n_cols / 32;
    size_t row_bytes = (size_t)nb * 34;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && n_rows >= 64)
    for (uint32_t r = 0; r < n_rows; r++) {
        const uint8_t *row = W + (size_t)r * row_bytes;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = row + (size_t)b * 34;
            uint16_t h; memcpy(&h, blk, 2);
            float sw = f16_lut[h];
            const int8_t *wq = (const int8_t *)(blk + 2);
            const float *xb = x + b * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 32; j++) bsum += (float)wq[j] * xb[j];
            acc += sw * bsum;
        }
        out[r] = acc;
    }
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void rope_neox(float *v, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta) {
    uint32_t half = head_dim / 2;
    for (uint32_t i = 0; i < half; i++) {
        double angle = (double)pos / pow((double)theta, (double)(2 * i) / (double)head_dim);
        float c = (float)cos(angle), s = (float)sin(angle);
        for (uint32_t h = 0; h < n_heads; h++) {
            uint32_t base = h * head_dim;
            float x0 = v[base + i], x1 = v[base + i + half];
            v[base + i] = x0 * c - x1 * s;
            v[base + i + half] = x0 * s + x1 * c;
        }
    }
}

static uint32_t forward_step(const Qwen2Model *m, float *k_cache, float *v_cache,
                             uint32_t max_seq, uint32_t token, uint32_t pos,
                             int use_q8, int threads, int compute_logits,
                             float *x, float *xb, float *xb2, float *q, float *k, float *v,
                             float *hb, float *hb2, float *att, float *logits,
                             float *xs, int8_t *xq) {
    uint32_t dim = m->dim, inter = m->inter, kv_dim = m->kv_dim, hd = m->head_dim;
    if (m->token_embd_type == GGML_TYPE_Q8_0) {
        uint32_t nb = dim / 32;
        const uint8_t *row = m->token_embd + (size_t)token * (size_t)nb * 34;
        for (uint32_t b = 0; b < nb; b++) {
            uint16_t h; memcpy(&h, row + b * 34, 2);
            float sc = f16_lut[h];
            const int8_t *qs = (const int8_t *)(row + b * 34 + 2);
            for (int j = 0; j < 32; j++) x[b * 32 + j] = sc * (float)qs[j];
        }
    } else {
        memcpy(x, m->token_embd + (size_t)token * dim * 4, dim * 4);
    }

    uint32_t kv_group = m->n_heads / m->n_kv_heads;
    float inv_sqrt_hd = 1.0f / sqrtf((float)hd);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        rmsnorm(xb, x, (const float *)m->layers[l].attn_norm, dim, m->rms_eps);
        if (use_q8) {
            quantize_q8_0(xb, dim, xs, xq);
            matmul_q8_q8(m->layers[l].attn_q, dim, dim, xs, xq, q, threads);
            matmul_q8_q8(m->layers[l].attn_k, kv_dim, dim, xs, xq, k, 1);
            matmul_q8_q8(m->layers[l].attn_v, kv_dim, dim, xs, xq, v, 1);
        } else {
            matmul_q8_f32(m->layers[l].attn_q, dim, dim, xb, q, threads);
            matmul_q8_f32(m->layers[l].attn_k, kv_dim, dim, xb, k, 1);
            matmul_q8_f32(m->layers[l].attn_v, kv_dim, dim, xb, v, 1);
        }
        if (m->layers[l].attn_q_bias) { const float *b = (const float *)m->layers[l].attn_q_bias; for (uint32_t i = 0; i < dim; i++) q[i] += b[i]; }
        if (m->layers[l].attn_k_bias) { const float *b = (const float *)m->layers[l].attn_k_bias; for (uint32_t i = 0; i < kv_dim; i++) k[i] += b[i]; }
        if (m->layers[l].attn_v_bias) { const float *b = (const float *)m->layers[l].attn_v_bias; for (uint32_t i = 0; i < kv_dim; i++) v[i] += b[i]; }

        rope_neox(q, m->n_heads, hd, pos, m->rope_theta);
        rope_neox(k, m->n_kv_heads, hd, pos, m->rope_theta);

        size_t kv_off = ((size_t)l * max_seq + pos) * kv_dim;
        memcpy(k_cache + kv_off, k, kv_dim * sizeof(float));
        memcpy(v_cache + kv_off, v, kv_dim * sizeof(float));

        for (uint32_t h = 0; h < m->n_heads; h++) {
            uint32_t kvh = h / kv_group;
            const float *qh = q + h * hd;
            float max_a = -1e30f;
            for (uint32_t t = 0; t <= pos; t++) {
                const float *kh = k_cache + ((size_t)l * max_seq + t) * kv_dim + kvh * hd;
                float dot = 0.0f;
                for (uint32_t d = 0; d < hd; d++) dot += qh[d] * kh[d];
                att[t] = dot * inv_sqrt_hd;
                if (att[t] > max_a) max_a = att[t];
            }
            float sum_e = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) { att[t] = expf(att[t] - max_a); sum_e += att[t]; }
            for (uint32_t t = 0; t <= pos; t++) att[t] /= sum_e;
            float *oh = xb + h * hd;
            memset(oh, 0, hd * sizeof(float));
            for (uint32_t t = 0; t <= pos; t++) {
                const float *vh = v_cache + ((size_t)l * max_seq + t) * kv_dim + kvh * hd;
                float w = att[t];
                for (uint32_t d = 0; d < hd; d++) oh[d] += w * vh[d];
            }
        }

        if (use_q8) {
            quantize_q8_0(xb, dim, xs, xq);
            matmul_q8_q8(m->layers[l].attn_output, dim, dim, xs, xq, xb2, threads);
        } else {
            matmul_q8_f32(m->layers[l].attn_output, dim, dim, xb, xb2, threads);
        }
        for (uint32_t i = 0; i < dim; i++) x[i] += xb2[i];

        rmsnorm(xb, x, (const float *)m->layers[l].ffn_norm, dim, m->rms_eps);
        if (use_q8) {
            quantize_q8_0(xb, dim, xs, xq);
            matmul_q8_q8(m->layers[l].ffn_gate, inter, dim, xs, xq, hb, threads);
            matmul_q8_q8(m->layers[l].ffn_up, inter, dim, xs, xq, hb2, threads);
        } else {
            matmul_q8_f32(m->layers[l].ffn_gate, inter, dim, xb, hb, threads);
            matmul_q8_f32(m->layers[l].ffn_up, inter, dim, xb, hb2, threads);
        }
        for (uint32_t i = 0; i < inter; i++) hb[i] = (hb[i] / (1.0f + expf(-hb[i]))) * hb2[i];

        if (use_q8) {
            quantize_q8_0(hb, inter, xs, xq);
            matmul_q8_q8(m->layers[l].ffn_down, dim, inter, xs, xq, xb2, threads);
        } else {
            matmul_q8_f32(m->layers[l].ffn_down, dim, inter, hb, xb2, threads);
        }
        for (uint32_t i = 0; i < dim; i++) x[i] += xb2[i];
    }

    if (!compute_logits) return 0;
    rmsnorm(xb, x, (const float *)m->output_norm, dim, m->rms_eps);
    if (use_q8) {
        quantize_q8_0(xb, dim, xs, xq);
        matmul_q8_q8(m->output, m->vocab_size, dim, xs, xq, logits, threads);
    } else {
        matmul_q8_f32(m->output, m->vocab_size, dim, xb, logits, threads);
    }
    uint32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < m->vocab_size; i++) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt_ids_str = NULL;
    uint32_t gen_tokens = 32;
    int threads = 1;
    int use_q8 = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (strcmp(argv[i], "--gen-tokens") == 0 && i + 1 < argc) gen_tokens = (uint32_t)atoi(argv[++i]);
        else if ((strcmp(argv[i], "--threads") == 0 || strcmp(argv[i], "-t") == 0) && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--f32") == 0) use_q8 = 0;
        else if (strcmp(argv[i], "--q8") == 0) use_q8 = 1;
    }
    if (!model_path || !prompt_ids_str) {
        fprintf(stderr, "Usage: c_qwen2_bench --model <gguf> --prompt-ids <csv> --gen-tokens <G> --threads <T> [--q8|--f32]\n");
        return 2;
    }

    init_f16_lut();
    FILE *fp = fopen(model_path, "rb");
    if (!fp) { perror("fopen"); return 2; }
    fseek(fp, 0, SEEK_END);
    size_t fsize = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsize);
    if (fread(buf, 1, fsize, fp) != fsize) { fprintf(stderr, "short read\n"); return 2; }
    fclose(fp);

    Qwen2Model m;
    load_model(buf, fsize, &m);

    uint32_t prompt_ids[2048];
    uint32_t p_len = 0;
    const char *p = prompt_ids_str;
    while (*p && p_len < 2048) {
        prompt_ids[p_len++] = (uint32_t)strtoul(p, (char **)&p, 10);
        if (*p == ',') p++;
    }

    uint32_t max_seq = p_len + gen_tokens + 16;
    float *k_cache = (float *)calloc((size_t)m.n_layers * max_seq * m.kv_dim, sizeof(float));
    float *v_cache = (float *)calloc((size_t)m.n_layers * max_seq * m.kv_dim, sizeof(float));
    float *x = (float *)calloc(m.dim, sizeof(float));
    float *xb = (float *)calloc(m.dim, sizeof(float));
    float *xb2 = (float *)calloc(m.dim, sizeof(float));
    float *q = (float *)calloc(m.dim, sizeof(float));
    float *k = (float *)calloc(m.kv_dim, sizeof(float));
    float *v = (float *)calloc(m.kv_dim, sizeof(float));
    float *hb = (float *)calloc(m.inter, sizeof(float));
    float *hb2 = (float *)calloc(m.inter, sizeof(float));
    float *att = (float *)calloc(max_seq, sizeof(float));
    float *logits = (float *)calloc(m.vocab_size, sizeof(float));
    uint32_t max_d = m.inter > m.dim ? m.inter : m.dim;
    float *xs = (float *)calloc(max_d / 32, sizeof(float));
    int8_t *xq = (int8_t *)calloc(max_d, sizeof(int8_t));

    double t0 = now_sec();
    uint32_t pos = 0, next_tok = 0;
    for (uint32_t i = 0; i < p_len; i++) {
        next_tok = forward_step(&m, k_cache, v_cache, max_seq, prompt_ids[i], pos++,
                                use_q8, threads, i + 1 == p_len,
                                x, xb, xb2, q, k, v, hb, hb2, att, logits, xs, xq);
    }
    double t1 = now_sec();
    uint32_t step0_id = next_tok;
    float step0_val = logits[next_tok];

    uint32_t *gen_ids = (uint32_t *)calloc(gen_tokens, sizeof(uint32_t));
    uint32_t decode_steps = 0;
    double t2 = now_sec();
    for (uint32_t s = 0; s < gen_tokens; s++) {
        gen_ids[s] = next_tok;
        if (s + 1 < gen_tokens) {
            next_tok = forward_step(&m, k_cache, v_cache, max_seq, next_tok, pos++,
                                    use_q8, threads, 1,
                                    x, xb, xb2, q, k, v, hb, hb2, att, logits, xs, xq);
            decode_steps++;
        }
    }
    double t3 = now_sec();

    double prompt_ms = (t1 - t0) * 1000.0;
    double gen_sec = decode_steps > 0 ? (t3 - t2) : 0.0;
    double gen_ms = gen_sec * 1000.0;
    double gen_tok_s = (decode_steps > 0 && gen_sec > 0.0) ? ((double)decode_steps / gen_sec) : 0.0;
    printf("mode=%s\nthreads=%d\nprompt_tokens=%u\ngen_tokens=%u\ndecode_steps=%u\nprompt_ms=%.3f\nprompt_tok_s=%.3f\ngen_ms=%.3f\ngen_tok_s=%.3f\nstep0_top_id=%u\nstep0_top_val=%.6f\ngen_ids=",
           use_q8 ? "c_q8" : "c_f32", threads, p_len, gen_tokens, decode_steps,
           prompt_ms, (double)p_len / (t1 - t0), gen_ms, gen_tok_s,
           step0_id, step0_val);
    for (uint32_t s = 0; s < gen_tokens; s++) printf("%s%u", s ? "," : "", gen_ids[s]);
    printf("\n");

    free(gen_ids); free(xq); free(xs); free(logits); free(att); free(hb2); free(hb);
    free(v); free(k); free(q); free(xb2); free(xb); free(x); free(v_cache); free(k_cache); free(buf);
    return 0;
}
