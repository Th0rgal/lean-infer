/* Included after activation quantization and MoeRoutedCtx. The caller
   holds both bank leases. All host scratch is private to this operation. */
static int moe_routed_cuda(const MoeRoutedCtx *c, uint64_t gu_id, uint64_t dn_id,
                           unsigned experts, unsigned tokens, unsigned hits) {
    if (c->b_gu->paged || c->b_dn->paged) return ENOTSUP;
    uint64_t cap;
    int rc = cuda_budget(getenv("LINFER_CUDA_MIB"), &cap);
    if (rc) return rc;
    /* Bound intermediate storage to < 28 MiB including the two route columns.
       At most 4096 hits per pair of launches. Only index full rows. */
    unsigned chunk = (1u << 21) / c->ei;
    if (chunk > 4096) chunk = 4096;
    if (chunk > hits) chunk = hits;
    size_t cells = (size_t)chunk * c->ei;
    size_t groups = cells / 64;
    uint32_t *routes = malloc(8u * chunk + 13u * cells + 8u * groups);
    if (!routes) return ENOMEM;
    float *gu = (float *)(routes + 2u * chunk);
    float *mid = gu + 2 * cells, *xs = mid + cells, *bs = xs + groups;
    int8_t *xq = (int8_t *)(bs + groups);
    pthread_mutex_lock(&cuda_mu);
    if (!gpu.lib) rc = linfer_cuda_open(&gpu, cap);
    if (!rc && (gpu.capacity != cap || gpu.error_op)) rc = EIO;
    unsigned ai = 0;
    for (unsigned start = 0; start < hits && !rc; start += chunk) {
        unsigned n = hits - start < chunk ? hits - start : chunk;
        for (unsigned j = 0; j < n; ++j) {
            while (ai < c->num_active && c->hit_off[c->active_eids[ai]+1] <= start+j) ++ai;
            if (ai == c->num_active) { rc = EINVAL; break; }
            routes[2*j] = c->active_eids[ai];
            routes[2*j+1] = c->hit_m[start+j];
        }
        if (rc) break;
        rc = linfer_cuda_apply(&gpu, gu_id, c->gu_off, c->b_gu->ptr + c->gu_off,
            c->gu_one * experts, c->xq_in, c->xs_in, c->bias_in, gu, c->bits,
            2*c->ei, c->h_dim/64, tokens, routes, experts, n);
        if (rc) break;
        for (unsigned j = 0; j < n; ++j) {
            routes[2*j+1] = j;
            const float *row = gu + (size_t)j * 2 * c->ei;
            for (unsigned i = 0; i < c->ei; ++i) {
                float g = row[i];
                mid[(size_t)j * c->ei+i] = (g / (1.f + expf(-g))) * row[c->ei+i];
            }
        }
        quant_act_tiles(mid, n, c->ei, c->do_fwht, c->offset, xq, xs, bs, gu);
        rc = linfer_cuda_apply(&gpu, dn_id, c->dn_off, c->b_dn->ptr + c->dn_off,
            c->dn_one * experts, xq, xs, bs, c->hit_dn_out + (size_t)start * c->h_dim,
            c->bits, c->h_dim, c->ei/64, n, routes, experts, n);
    }
    pthread_mutex_unlock(&cuda_mu);
    free(routes);
    return rc;
}
