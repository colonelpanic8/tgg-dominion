#include <stddef.h>
#include <stdint.h>
#include "search.h"

extern void *dlsym(void *, const char *);
extern int printf(const char *, ...);
extern int fflush(void *);
extern int native_seat(void *, uint8_t *, uint8_t *);
extern void *memcpy(void *, const void *, size_t);

enum {
    GAME_BYTES = 0x5f088,
    YIELD_AT = 0x20,
    PLAYER_COUNT = 0xd38,
    GAME_VERSION = 0xd48,
    KINGDOM_AT = 0xd4c,
    SIM_STYLE = 0x1504,
    CARD_COUNT = 0x1520,
    ACTIVE_PLAYER = 0x19cc,
    ROUND = 0x19dc,
    END_REASON = 0x19f0,
    GAME_OVER = 0x1a04,
    YIELD_ERROR = 0x1a20,
    COROUTINE_AT = 0x5f080,
    CHOICE_KIND = 0x04,
    CHOICE_HINT = 0x40,
    CHOICE_PLAYER = 0x50,
    CHOICE_SIZE = 0x6c,
    CHOICE_CARDS = 0x70,
    FIRST_CARD_ZONE = 0x1a50,
    CARD_BYTES = 100,
    COPPER = 0x104,
    FIRST_SUPPLY = 7,
    LAST_SUPPLY = 32,
    CLIENT_KIND = 0x5068,
    LOCAL_GAME_SAVE = 0x5098,
    SAVE_PLAYER_COUNT = 0x11a8,
    SAVE_FIRST_PLAYER_TYPE = 0x5c,
    SAVE_FIRST_PLAYER_WHO = 0x64,
    SAVE_PLAYER_BYTES = 0x22c,
};

static void set_word(uint8_t *bytes, unsigned offset, uint32_t value)
{
    memcpy(bytes + offset, &value, sizeof(value));
}

static uint32_t word(const uint8_t *bytes, unsigned offset)
{
    uint32_t value;
    memcpy(&value, bytes + offset, sizeof(value));
    return value;
}

enum { STATE_BYTES = 83632, ENCODER = 0x43ae81, BOARD_PILE = 0x59d79d };

static void hex(const uint8_t *bytes, unsigned size)
{
    static const char digits[] = "0123456789abcdef";
    char line[2 * 256 + 1];
    while (size) {
        unsigned n = size < 256 ? size : 256;
        for (unsigned i = 0; i < n; ++i) {
            line[2 * i] = digits[bytes[i] >> 4];
            line[2 * i + 1] = digits[bytes[i] & 15];
        }
        line[2 * n] = 0;
        printf("%s", line);
        bytes += n;
        size -= n;
    }
}

/* One decision as the native engine sees it: the yield, every card's place, and the
   StateInput its own encoder builds for the deciding player. */
static void dump_decision(void *library, uint8_t *game, uint8_t *yield)
{
    const uint8_t *board = dlsym(library, "_Z12DomBoardPileR7DomGamei");
    unsigned (*what)(void *, unsigned) = dlsym(library, "_Z8CardWhatRK7DomGame6CardID");
    unsigned (*ability_source)(void *, unsigned) =
        dlsym(library, "_Z13AbilitySourceRK7DomGame9AbilityID");
    void (*encode)(void *, void *, int, void *) =
        (void (*)(void *, void *, int, void *))(board - BOARD_PILE + ENCODER);
    _Alignas(16) static uint8_t state[STATE_BYTES];
    unsigned player = word(yield, CHOICE_PLAYER);
    unsigned kind = word(yield, CHOICE_KIND);
    unsigned size = word(yield, CHOICE_SIZE);
    printf("Y %u %u %u %u %u %u %u %u %u %u %u", word(game, ROUND), word(game, ACTIVE_PLAYER),
           player, kind, word(yield, CHOICE_HINT), word(yield, 0x54), word(yield, 0x58),
           word(yield, 0x60), word(yield, 0x5c), size, word(yield, 0x54) == 3 ?
           ability_source(game, word(yield, 0x58)) : 0);
    for (unsigned i = 0; i < size && i < 800; ++i) {
        unsigned id = word(yield, CHOICE_CARDS + i * 4);
        printf(" %u:%u", id, kind == 6 ? ability_source(game, id) : what(game, id));
    }
    printf("\nG ");
    hex(yield, 0x70);
    printf("\nC");
    unsigned cards = word(game, CARD_COUNT);
    for (unsigned id = 1; id < cards && id < 800; ++id)
        printf(" %u:%u:%d:%u", word(game, 0x1a4c + id * CARD_BYTES),
               word(game, FIRST_CARD_ZONE + id * CARD_BYTES),
               (int)word(game, 0x1a70 + id * CARD_BYTES), word(game, 0x1a6c + id * CARD_BYTES));
    printf("\n");
    for (unsigned i = 0; i < sizeof(state); ++i)
        state[i] = 0;
    encode(game, yield, (int)player, state);
    unsigned rows = state[0] | state[1] << 8;
    printf("S ");
    hex(state, 0x18);
    printf("\n");
    for (unsigned row = 1; row < rows && row < 800; ++row) {
        printf("R %u ", row);
        hex(state + 0x18 + row * 104, 104);
        printf("\n");
    }
    for (unsigned p = 0; p < word(game, PLAYER_COUNT) && p < 6; ++p) {
        printf("P %u ", p);
        hex(state + 0x14518 + p * 68, 68);
        printf("\n");
    }
    fflush(NULL);
}

static void log_yield(const char *step, const uint8_t *game, const uint8_t *yield)
{
    printf("%s player=%u active=%u kind=%u hint=%u cards=%u game_cards=%u error=%d\n",
           step, word(yield, CHOICE_PLAYER), word(game, ACTIVE_PLAYER),
           word(yield, CHOICE_KIND), word(yield, CHOICE_HINT),
           word(yield, CHOICE_SIZE), word(game, CARD_COUNT), (int)word(game, YIELD_ERROR));
    fflush(NULL);
}

static int opening_buy(void *library, uint8_t *game, uint8_t *yield,
                       void (*resume)(void **), void **co, unsigned coins)
{
    unsigned (*what)(void *, unsigned) = dlsym(library, "_Z8CardWhatRK7DomGame6CardID");
    const uint8_t *(*pile_at)(void *, int) = dlsym(library, "_Z12DomBoardPileR7DomGamei");
    if (!what || !pile_at || word(yield, CHOICE_KIND) != 1 || word(yield, CHOICE_HINT) != 2)
        return 0;
    unsigned count = 0;
    for (unsigned i = 0; i < word(yield, CHOICE_SIZE); ++i) {
        unsigned id = word(yield, CHOICE_CARDS + i * 4);
        unsigned physical = id & 0xffff;
        if (physical >= word(game, CARD_COUNT))
            return 0;
        unsigned zone = word(game, FIRST_CARD_ZONE + physical * CARD_BYTES);
        if (zone > LAST_SUPPLY && what(game, id) == COPPER)
            set_word(yield, CHOICE_CARDS + count++ * 4, id);
    }
    printf("opening-coppers %u\n", count);
    if (count != coins)
        return 0;
    set_word(yield, CHOICE_SIZE, count);
    resume(co);
    if (word(game, YIELD_ERROR) || word(yield, CHOICE_PLAYER) != 0 ||
        word(yield, CHOICE_KIND) != 1 || word(yield, CHOICE_HINT) != 3)
        return 0;

    printf("opening-piles");
    for (int i = FIRST_SUPPLY; i <= LAST_SUPPLY; ++i) {
        const uint8_t *pile = pile_at(game, i);
        unsigned card = word(pile, 0);
        if (!card)
            continue;
        count = 0;
        for (unsigned id = word(pile, 8); id && id < 800 && count < 800;
             id = word(game, 0x1aa4 + id * CARD_BYTES))
            ++count;
        printf(" %u=%u", card, count);
    }
    printf("\nopening-options");
    for (unsigned i = 0; i < word(yield, CHOICE_SIZE); ++i)
        printf(" %u", what(game, word(yield, CHOICE_CARDS + i * 4)));
    printf("\n");
    return 1;
}

int search_game(void *library, int complete, int policy_seat, int human, const SearchSetup *setup)
{
    void (*init_cards)(void) = dlsym(library, "_Z14CardLookupInitv");
    void (*seed)(void *, uint64_t, uint64_t) = dlsym(library, "_Z12RandomPCGSetyy");
    void (*start)(void *) = dlsym(library, "_Z12DomGameStartPv");
    void *(*coroutine)(void (*)(void *), void *) =
        dlsym(library, "_Z7co_callPFvPvES_");
    void (*resume)(void **) = dlsym(library, "_Z9co_resumeRPv");
    void (*destroy)(void **) = dlsym(library, "_Z10co_destroyRPv");
    void (*init_search)(int, void *) = dlsym(library, "_Z9MCTS_Init9PlayerWhoR10MCTSConfig");
    void (*root)(void *, void *, int) = dlsym(library, "_Z15MCTS_CreateRootRK7DomGameR8DomYield9PlayerWho");
    void (*run)(void *, unsigned char *, float, _Bool) =
        dlsym(library, "_Z8MCTS_RunRK8DomYieldRNSt6__ndk16atomicIbEEfb");
    void (*best)(void *, void *) = dlsym(library, "_Z16MCTS_ExtractBestRK7DomGameR8DomYield");
    void (*prior)(void *, void *, int, _Bool) =
        dlsym(library, "_Z17MCTS_ExtractPriorRK7DomGameR8DomYield9PlayerWhob");
    void **client = dlsym(library, "gClient");
    uint8_t *client_storage = dlsym(library, "gClientStorage");
    void (*scores)(void *, int *) = dlsym(library, "_Z12PlayerScoresR7DomGamePi");
    if (!scores || !client || !client_storage || !init_cards || !seed || !start || !coroutine || !resume || !destroy ||
        !init_search || !root || !run || !best || !prior)
        return 1;

    _Alignas(16) static uint8_t game[GAME_BYTES];
    _Alignas(16) static uint8_t configuration[0x84];
    const uint32_t default_kingdom[KINGDOM_PILES] = {
        512, 513, 514, 516, 517, 518, 522, 526, 533, 536,
    };
    uint8_t *yield = game + YIELD_AT;
    void *co;
    *client = client_storage;
    set_word(client_storage, CLIENT_KIND, 1);
    const unsigned players = setup->players ? setup->players : 2;
    set_word(client_storage, LOCAL_GAME_SAVE + SAVE_PLAYER_COUNT, players);
    for (unsigned player = 0; player < players; ++player) {
        unsigned seat = LOCAL_GAME_SAVE + player * SAVE_PLAYER_BYTES;
        set_word(client_storage, seat + SAVE_FIRST_PLAYER_WHO, player);
        set_word(client_storage, seat + SAVE_FIRST_PLAYER_TYPE, 3);
    }
    seed(game, setup->seed, 0);
    set_word(game, PLAYER_COUNT, players);
    set_word(game, GAME_VERSION, 24);
    set_word(game, SIM_STYLE, 1);
    memcpy(game + KINGDOM_AT, setup->kingdom ? setup->kingdom : default_kingdom,
           sizeof(default_kingdom));
    /* Landscapes: DomGameSetupBoard adds each one named here to slots 0x22-0x25. */
    for (unsigned i = 0; i < setup->landscapes; ++i)
        set_word(game, 0xd74 + i * 0x3c, setup->landscape[i]);

    init_cards();
    /* Hard defaults from DomAIInitOne, with the iteration budget reduced for the probe. */
    set_word(configuration, 0x04, 75);
    set_word(configuration, 0x08, 0x46998800);
    set_word(configuration, 0x0c, 0x3f52617c);
    set_word(configuration, 0x10, 0x38d1b717);
    set_word(configuration, 0x14, 30);
    set_word(configuration, 0x1c, setup->iterations);
    set_word(configuration, 0x20, 0x40800000);
    set_word(configuration, 0x34, 0x3f19999a);
    set_word(configuration, 0x38, 0x3f800000);
    set_word(configuration, 0x4c, 0x3f19999a);
    init_search(0, configuration);
    if (complete)
        for (unsigned p = 1; p < players; ++p)
            init_search((int)p, configuration);
    printf("seat 0=%s, seat 1=%s, MCTS target iterations=%u\n",
           policy_seat == 0 ? "policy" : "MCTS",
           human ? "player" : policy_seat == 1 ? "policy" : "MCTS", setup->iterations);
    log_yield("configured", game, yield);
    co = coroutine(start, game);
    memcpy(game + COROUTINE_AT, &co, sizeof(co));
    resume(&co);
    log_yield("first yield", game, yield);
    if (setup->opening_coins && !opening_buy(library, game, yield, resume, &co, setup->opening_coins)) {
        destroy(&co);
        return 1;
    }

    unsigned decisions = 0;
    int cutoff = 0;
    while (!game[GAME_OVER] && decisions < 1800) {
        if (setup->rounds && word(game, ROUND) >= setup->rounds && word(game, ACTIVE_PLAYER) == 0) {
            cutoff = 1;
            break;
        }
        unsigned player = word(yield, CHOICE_PLAYER);
        if (word(game, YIELD_ERROR) || player >= players || !word(yield, CHOICE_KIND)) {
            log_yield("invalid yield", game, yield);
            destroy(&co);
            return 1;
        }
        if (human && player == 1) {
            int input = native_seat(library, game, yield);
            if (input <= 0) {
                destroy(&co);
                return input < 0;
            }
        } else if ((int)player == policy_seat || setup->dump) {
            if (setup->dump)
                dump_decision(library, game, yield);
            prior(game, yield, player, 0);
        } else {
            root(game, yield, player);
            if (!complete)
                log_yield("root built", game, yield);
            unsigned char cancelled = 0;
            run(yield, &cancelled, 1.0f, 0);
            if (!complete)
                log_yield("search ran", game, yield);
            best(game, yield);
        }
        if (setup->opening_coins) {
            unsigned (*what)(void *, unsigned) = dlsym(library, "_Z8CardWhatRK7DomGame6CardID");
            unsigned count = word(yield, CHOICE_SIZE);
            if (count > 1) {
                destroy(&co);
                return 1;
            }
            printf("opening-choice %u\n", count ? what(game, word(yield, CHOICE_CARDS)) : 0);
        }
        if (!setup->dump)
            log_yield("chosen", game, yield);
        else {
            printf("A");
            for (unsigned i = 0; i < word(yield, CHOICE_SIZE) && i < 800; ++i)
                printf(" %u", word(yield, CHOICE_CARDS + i * 4));
            printf("\n");
        }
        ++decisions;
        resume(&co);
        if (!complete) {
            log_yield("move applied", game, yield);
            break;
        }
    }

    if (game[GAME_OVER] || cutoff) {
        int vp[6] = {0};
        scores(game, vp);
        printf("%s after %u decisions, round %u, VP %d–%d, end reason %u\n",
               cutoff ? "round cutoff" : "game over", decisions, word(game, ROUND),
               vp[0], vp[1], word(game, END_REASON));
        fflush(NULL);
    }
    destroy(&co);
    return (complete && !game[GAME_OVER] && !cutoff) || word(game, YIELD_ERROR) != 0;
}
