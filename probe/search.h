#include <stdint.h>

enum { KINGDOM_PILES = 10 };

typedef struct {
    unsigned iterations;
    unsigned rounds;
    unsigned seed;
    unsigned opening_coins;
    const uint32_t *kingdom;
    unsigned dump;
    unsigned landscapes;
    unsigned players;
    const uint32_t *landscape;
} SearchSetup;

int search_game(void *library, int complete, int policy_seat, int human, const SearchSetup *setup);
