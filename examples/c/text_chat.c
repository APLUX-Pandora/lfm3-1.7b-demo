#include <stdio.h>
#include <stdlib.h>

#include "pandora_lfm3_1p7b.h"

int main(int argc, char** argv) {
    const char* model_dir = (argc > 1) ? argv[1] : "models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu";
    char err[1024] = {0};

    lfm3_model_t* model = NULL;
    lfm3_status_t st = lfm3_model_open(model_dir, NULL, &model, err, sizeof(err));
    if (st != LFM3_OK) {
        fprintf(stderr, "lfm3_model_open failed (%d): %s\n", (int)st, err);
        return 1;
    }

    const lfm3_message_t msgs[] = {
        {"user", "My name is Alice. What is the capital of France?"}
    };
    lfm3_generate_options_t opts = lfm3_generate_options_default();
    opts.max_new_tokens = 128;

    lfm3_result_t res = {0};
    st = lfm3_generate(model, msgs, 1, &opts, &res, err, sizeof(err));
    if (st != LFM3_OK) {
        fprintf(stderr, "lfm3_generate failed (%d): %s\n", (int)st, err);
        lfm3_model_destroy(model);
        return 1;
    }

    printf("Answer: %s\n", res.text ? res.text : "");
    printf("Finish reason: %d\n", (int)res.finish_reason);

    lfm3_result_free(&res);
    lfm3_model_destroy(model);
    return 0;
}
