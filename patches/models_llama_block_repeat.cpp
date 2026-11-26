    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // [DIM-XCHG BLOCK-REPEAT] env LLAMA_BLOCK_REPEAT=a:b -> layers a..b executed twice
    // (true block-repeat: second pass feeds on first pass's output; per-layer weights and
    //  KV slots are their own, second pass overwrites the same KV positions). No retraining,
    //  no aliasing — this is the real-loop instrument that complements the single-pair
    //  merge probe (LLAMA_ALIAS_PAIR) and the middle-loop weight alias (LLAMA_LAYER_ALIAS).
    int br_a = -1, br_b = -1;
    if (const char * br_env = getenv("LLAMA_BLOCK_REPEAT")) {
        if (sscanf(br_env, "%d:%d", &br_a, &br_b) == 2) {
            if (br_a < 0 || br_b >= n_layer || br_a > br_b) {
                br_a = -1; br_b = -1;
            }
        } else {
            br_a = -1; br_b = -1;
        }
    }
    std::vector<int> br_order;
    br_order.reserve(n_layer + (br_a >= 0 ? (br_b - br_a + 1) : 0));
    for (int il = 0; il < n_layer; ++il) {
        br_order.push_back(il);
    }
    if (br_a >= 0) {
        for (int il = br_a; il <= br_b; ++il) {
            br_order.push_back(il);
        }
    }

    // [DIM-XCHG] pair-rescale: env LLAMA_PAIR_RESCALE=r -> when LLAMA_ALIAS_PAIR=k is
    // active, the aliased layer (k+1) output is scaled by r (norm-mismatch compensation
    // for the day-2 experiment: does rescaling the amplitude rescue the sacred pair?).
    float br_rescale = 1.0f;
    int br_pair_k = -1;
    if (const char * pk = getenv("LLAMA_ALIAS_PAIR")) {
        if (pk[0]) {
            br_pair_k = atoi(pk);
            if (br_pair_k < 0) br_pair_k = -1;
        }
    }
    if (const char * rs = getenv("LLAMA_PAIR_RESCALE")) {
        if (rs[0]) {
            br_rescale = atof(rs);
            if (br_rescale <= 0.0f) br_rescale = 1.0f;
        }
    }

    for (size_t br_oi = 0; br_oi < br_order.size(); ++br_oi) {
        const int il = br_order[br_oi];
        const bool br_first = (br_oi < (size_t) n_layer);
        if (br_first) {
            res->t_layer_inp[il] = inpL;
        }

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (hparams.use_kq_norm) {
                // Llama4TextL2Norm
                Qcur = ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
