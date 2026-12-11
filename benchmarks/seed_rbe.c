#include <stdlib.h>

__attribute__((constructor)) static void seed_rbe(void)
{
    const char *seed = getenv("MRBE_RANDOM_SEED");
    if (seed != NULL) {
        srand((unsigned int) strtoul(seed, NULL, 10));
    }
}
