        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    load_tensors_hadamard();

    // [DIM-XCHG PATCH v3.1] layer-aliasing modes (real-loop-shaped instruments):
    //  1) LLAMA_ALIAS_PAIR=k      : single-pair probe — only layers[k+1] aliases layers[k];
    //                                all other layers fully independent (sensitivity scan).
    //  2) LLAMA_ALIAS_PAIRS=a,b,c : multi-pair — each listed layers[k+1] aliases layers[k]
    //                                (out-of-sample composition tests).
    //  3) LLAMA_LAYER_ALIAS=N     : middle-loop — stem (layer 0) and tail (layer L-1)
    //                                preserved; middle layers 1..L-2 grouped N per head
    //                                (N=28 on a 30-layer model = "28 middle layers x 2
    //                                passes", the controlled minimal form of GLM-5.4/Inkling
    //                                looping). Execution always runs every layer.
    //  Only safe for plain attention architectures. Default (all unset) = no-op.
    const char * pairs_env = getenv("LLAMA_ALIAS_PAIRS");
    const char * pair_env  = getenv("LLAMA_ALIAS_PAIR");
    const char * alias_env = getenv("LLAMA_LAYER_ALIAS");
    if (pairs_env && pairs_env[0]) {
        char * buf = strdup(pairs_env);
        int count = 0;
        for (char * tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
            const int k = atoi(tok);
            if (k >= 0 && (size_t) k + 1 < layers.size()) {
                layers[k + 1] = layers[k];
                count++;
            }
        }
        free(buf);
        LLAMA_LOG("%s: DIM-XCHG multi-pair aliasing: %d pairs\n", __func__, count);
    } else if (pair_env && pair_env[0]) {
        const int k = atoi(pair_env);
        if (k >= 0 && (size_t) k + 1 < layers.size()) {
            layers[k + 1] = layers[k];
            LLAMA_LOG("%s: DIM-XCHG single-pair alias: layer %d+1 -> layer %d\n", __func__, k, k);
        }
    } else if (alias_env) {
        const int group = atoi(alias_env);
        if (group > 1 && layers.size() >= 3) {
            const size_t L = layers.size();
            for (size_t il = 1; il + 1 < L; ++il) {
                const size_t idx = il - 1;
                const size_t c = (idx / group) * group + 1;
                if (c != il) {
                    layers[il] = layers[c];
                }
            }
            LLAMA_LOG("%s: DIM-XCHG middle-loop aliasing: group=%d, middle=%zu layers -> %zu groups (stem+tail preserved)\n",
                    __func__, group, L - 2, (L - 2 + group - 1) / group);
        }
    }

    return true;
}

