#include <stddef.h>
#include <stdint.h>
#include "search.h"

extern void *dlopen(const char *, int);
extern void *dlsym(void *, const char *);
extern char *dlerror(void);
extern int printf(const char *, ...);
extern int puts(const char *);
extern int fflush(void *);
extern unsigned long strtoul(const char *, char **, int);
extern int strcmp(const char *, const char *);
extern int read(int, void *, unsigned int);
extern int write(int, const void *, unsigned int);
extern void *calloc(size_t, size_t);
extern void *malloc(size_t);
extern void free(void *);
extern void *fopen(const char *, const char *);
extern int fseek(void *, long, int);
extern long ftell(void *);
extern size_t fread(void *, size_t, size_t, void *);
extern int fclose(void *);
extern void *memcpy(void *, const void *, size_t);

enum ProbeMode {
    FIXTURES,
    STREAM,
    SEARCH_SMOKE,
    SEARCH_GAME,
    POLICY_FIRST,
    POLICY_SECOND,
    PLAY_NATIVE,
    SEARCH_OPENING,
    ENCODE_DUMP,
};

typedef struct {
    const char *name;
    uint32_t name_padding;
    const int32_t *shape;
    uint32_t shape_padding;
    uint64_t rank;
    const float *values;
    uint32_t values_padding;
    uint64_t count;
} Entry;

typedef struct {
    Entry *entries;
    uint64_t count;
} Net;

typedef struct {
    Net *net;
} AssetData;

typedef struct {
    AssetData *data;
    uint8_t unused[24];
    int32_t references;
} Asset;

_Static_assert(sizeof(void *) == 4, "requires the ARM32 library ABI");
_Static_assert(sizeof(Entry) == 40 && offsetof(Entry, shape) == 8 &&
               offsetof(Entry, rank) == 16 && offsetof(Entry, values) == 24 &&
               offsetof(Net, count) == 8, "asset pointer slots");
_Static_assert(offsetof(Asset, references) == 0x1c, "XAsset reference count");

static uint8_t *read_asset(const char *path)
{
    void *file = fopen(path, "rb");
    if (!file)
        return NULL;
    uint8_t *bytes = NULL;
    if (fseek(file, 0, 2) == 0) {
        long size = ftell(file);
        if (size > 16 && fseek(file, 0, 0) == 0) {
            bytes = malloc((size_t)size);
            if (bytes && fread(bytes, 1, (size_t)size, file) != (size_t)size) {
                free(bytes);
                bytes = NULL;
            }
        }
    }
    fclose(file);
    return bytes;
}

static uint32_t read_u32(const uint8_t *bytes)
{
    return bytes[0] | (uint32_t)bytes[1] << 8 |
           (uint32_t)bytes[2] << 16 | (uint32_t)bytes[3] << 24;
}

static void copper_pile(int16_t *state)
{
    enum { COPPER = 0x104, CARD_ROW_BYTES = 0x68 };
    const uint32_t card = COPPER;
    const uint32_t treasure_flag = 4;
    const uint32_t supply_zone = 2;
    uint8_t *row = (uint8_t *)state + CARD_ROW_BYTES;
    memcpy(row + 0x18, &card, sizeof(card));
    memcpy(row + 0x20, &treasure_flag, sizeof(treasure_flag));
    memcpy(row + 0x28, &supply_zone, sizeof(supply_zone));
    state[(CARD_ROW_BYTES + 0x32) / 2] = 12;
    state[0] = 2;
}

enum { STATE_BYTES = 83632, MAX_CARDS = 800, MAX_OPTIONS = 128 };

typedef void Compute(int, void *, float *, float *, float *, int, int, int, unsigned);
typedef float Policy(int, int, int, const unsigned *, int, const int *, int,
                     int, int, int, unsigned, _Bool);

typedef struct {
    uint32_t viewer;
    uint32_t hint;
    uint32_t source;
    uint32_t options;
    uint32_t list_choice;
} Request;

enum { MAX_OKS = 16 };

/* One candidate as ComputePolicy takes it: cards, OK choices (modes), a named card,
   a number and where a pile of cards comes from. */
typedef struct {
    uint32_t count;
    uint32_t cards[MAX_CARDS];
    uint32_t oks_count;
    uint32_t oks[MAX_OKS];
    uint32_t extra[3];
} Selection;

static int read_exact(void *buffer, unsigned size)
{
    uint8_t *bytes = buffer;
    unsigned consumed = 0;
    while (consumed < size) {
        int got = read(0, bytes + consumed, size - consumed);
        if (got <= 0)
            return got == 0 && consumed == 0 ? 0 : -1;
        consumed += (unsigned)got;
    }
    return 1;
}

static int write_exact(const void *buffer, unsigned size)
{
    const uint8_t *bytes = buffer;
    while (size) {
        int sent = write(1, bytes, size);
        if (sent <= 0)
            return 0;
        bytes += sent;
        size -= (unsigned)sent;
    }
    return 1;
}

static int serve(Compute *compute, Policy *policy)
{
    _Alignas(16) static int16_t state[STATE_BYTES / sizeof(int16_t)];
    static Selection selections[MAX_OPTIONS];
    static float logits[MAX_OPTIONS];
    Request req;
    int status;
    while ((status = read_exact(&req, sizeof(req))) == 1) {
        if (req.viewer > 5 || req.hint >= 61 || req.source >= MAX_CARDS ||
            req.options > MAX_OPTIONS || req.list_choice > 1 ||
            read_exact(state, sizeof(state)) != 1 || state[0] < 1 || state[0] > MAX_CARDS)
            return 1;

        for (unsigned i = 0; i < req.options; ++i) {
            Selection *sel = &selections[i];
            if (read_exact(&sel->count, sizeof(sel->count)) != 1 || sel->count >= MAX_CARDS)
                return 1;
            if (sel->count && read_exact(sel->cards, sel->count * sizeof(*sel->cards)) != 1)
                return 1;
            for (unsigned j = 0; j < sel->count; ++j) {
                if (sel->cards[j] >= (unsigned)state[0])
                    return 1;
            }
            if (read_exact(&sel->oks_count, sizeof(sel->oks_count)) != 1 ||
                sel->oks_count > MAX_OKS ||
                (sel->oks_count &&
                 read_exact(sel->oks, sel->oks_count * sizeof(*sel->oks)) != 1) ||
                read_exact(sel->extra, sizeof(sel->extra)) != 1)
                return 1;
        }
        float scores[6] = {0};
        float relative[6] = {0};
        float win[6] = {0};
        compute(0, state, win, scores, relative, 2, req.viewer, req.hint, req.source);
        for (unsigned i = 0; i < req.options; ++i) {
            Selection *sel = &selections[i];
            logits[i] = policy(0, req.viewer, req.hint, sel->cards, sel->count,
                               sel->oks_count ? (const int *)sel->oks : NULL, (int)sel->oks_count,
                               (int)sel->extra[0], (int)sel->extra[1], (int)sel->extra[2],
                               req.source, req.list_choice && sel->count > 0);
        }
        if (!write_exact(win, 2 * sizeof(*win)) || !write_exact(scores, 2 * sizeof(*scores)) ||
            !write_exact(relative, 2 * sizeof(*relative)) ||
            !write_exact(logits, req.options * sizeof(*logits)))
            return 1;
    }
    return status != 0;
}

static int catalog(void *library)
{
    int (*cards)(int, const uint8_t **) =
        dlsym(library, "_Z9DomExpGet12DomExpansionRPK10DomCardDef");
    if (!cards) {
        puts(dlerror());
        return 1;
    }
    for (int expansion = 1; expansion <= 21; ++expansion) {
        const uint8_t *row;
        int count = cards(expansion, &row);
        for (int i = 0; i < count; ++i, row += 0x698) {
            const char *name;
            memcpy(&name, row + 0x58, sizeof(name));
            unsigned card = read_u32(row + 0x8c);
            if (name && *name && card)
                printf("%u\t%u\t%u\t%s\n", card, read_u32(row + 0x98),
                       read_u32(row + 0x9c), name);
        }
    }
    return 0;
}

static int probe(void *library, enum ProbeMode mode, const SearchSetup *setup)
{
    void (*load)(int, Asset *) = dlsym(library, "_Z14LoadWeightsTGG9PlayerWhoP6XAsset");
    Compute *compute =
        dlsym(library, "_Z10ComputeNet9PlayerWhoR10StateInputPfS2_S2_iS_15DomChoiceAIHint6CardID");
    Policy *policy =
        dlsym(library, "_Z13ComputePolicy9PlayerWhoS_15DomChoiceAIHintP6CardIDiP13DomOKTypeEnumi11DomCardEnumi8MapWhereS1_b");
    void (*unload)(int) = dlsym(library, "_Z11FreeWeights9PlayerWho");
    if (!load || !compute || !policy || !unload) {
        puts(dlerror());
        return 1;
    }

    /* The host validates the checkpoint's layout before launching this probe. */
    uint8_t *payload = read_asset("/checkpoint");
    if (!payload) {
        puts("Could not read checkpoint");
        return 1;
    }
    unsigned count = read_u32(payload + 8);
    const uint8_t *table = payload + read_u32(payload);
    Entry *entries = calloc(count, sizeof(*entries));
    if (!entries) {
        free(payload);
        return 1;
    }
    for (unsigned index = 0; index < count; ++index) {
        const uint8_t *record = table + index * 40;
        entries[index] = (Entry){
            .name = (const char *)(payload + read_u32(record)),
            .shape = (const int32_t *)(payload + read_u32(record + 8)),
            .rank = read_u32(record + 16),
            .values = (const float *)(payload + read_u32(record + 24)),
            .count = read_u32(record + 32),
        };
    }
    Net net = {entries, count};
    AssetData data = {&net};
    Asset asset = { .data = &data };
    load(0, &asset);
    if (mode != FIXTURES) {
        const int complete = (mode >= SEARCH_GAME && mode <= PLAY_NATIVE) || mode == ENCODE_DUMP;
        const int both_seats = complete && mode != PLAY_NATIVE;
        const int seats = mode == ENCODE_DUMP && setup->players ? (int)setup->players : 2;
        if (both_seats)
            for (int p = 1; p < seats; ++p)
                load(p, &asset);
        const int policy_seat = mode == POLICY_FIRST ? 0 : mode == POLICY_SECOND ? 1 :
            mode == ENCODE_DUMP ? 2 : -1;
        const int result = mode == STREAM ? serve(compute, policy) :
            search_game(library, complete, policy_seat, mode == PLAY_NATIVE, setup);
        if (both_seats)
            for (int p = 1; p < seats; ++p)
                unload(p);
        unload(0);
        free(entries);
        free(payload);
        return result;
    }
    /* Synthetic states cover the value heads and a policy logit with a card row. */
    _Alignas(16) static int16_t state[83632 / sizeof(int16_t)];
    state[4] = 2;
    for (int fixture = 0; fixture < 3; ++fixture) {
        if (fixture == 1)
            state[1] = 1;
        if (fixture == 2)
            copper_pile(state);
        float win[6] = {0};
        float score[6] = {0};
        float relative[6] = {0};
        compute(0, state, win, score, relative, 2, 0, 0, 0);
        printf("fixture=%d win=(%.9g,%.9g) score=(%.9g,%.9g) relative=(%.9g,%.9g)\n",
               fixture, win[0], win[1], score[0], score[1], relative[0], relative[1]);
        if (fixture == 2) {
            const unsigned candidate = 1;
            float logit = policy(0, 0, 0, &candidate, 1, NULL, 0, 0, 0, 0, 0, 0);
            printf("fixture=%d policy_hint_0_card_1=%.9g\n", fixture, logit);
        }
    }
    unload(0);
    free(entries);
    free(payload);
    return 0;
}

int main(int argc, char **argv)
{
    void *library = dlopen("/libTGGAndroid.so", 2);
    if (!library) {
        puts(dlerror());
        return 1;
    }
    if (argc == 2 && strcmp(argv[1], "--cards") == 0)
        return catalog(library);
    enum ProbeMode mode = FIXTURES;
    if (argc >= 2 && strcmp(argv[1], "--stream") == 0)
        mode = STREAM;
    else if (argc >= 2 && strcmp(argv[1], "--search-smoke") == 0)
        mode = SEARCH_SMOKE;
    else if (argc >= 2 && strcmp(argv[1], "--search-game") == 0)
        mode = SEARCH_GAME;
    else if (argc >= 2 && strcmp(argv[1], "--policy-vs-search") == 0)
        mode = POLICY_FIRST;
    else if (argc >= 2 && strcmp(argv[1], "--search-vs-policy") == 0)
        mode = POLICY_SECOND;
    else if (argc >= 2 && strcmp(argv[1], "--play-native") == 0)
        mode = PLAY_NATIVE;
    else if (argc >= 2 && strcmp(argv[1], "--search-opening") == 0)
        mode = SEARCH_OPENING;
    else if (argc >= 2 && strcmp(argv[1], "--encode-dump") == 0)
        mode = ENCODE_DUMP;
    SearchSetup setup = {
        .iterations = mode == SEARCH_SMOKE ? 12 : 36,
        .seed = 42,
        .dump = mode == ENCODE_DUMP,
    };
    if (mode >= SEARCH_SMOKE && argc >= 3)
        setup.iterations = strtoul(argv[2], NULL, 10);
    if (!setup.iterations || setup.iterations > 10000)
        return 1;
    if (argc >= 4)
        setup.rounds = strtoul(argv[3], NULL, 10);
    if (argc >= 5)
        setup.seed = strtoul(argv[4], NULL, 10);
    if (argc >= 6)
        setup.opening_coins = strtoul(argv[5], NULL, 10);
    uint32_t kingdom[KINGDOM_PILES];
    uint32_t landscape[4];
    if (argc >= 6 + KINGDOM_PILES && argc <= 6 + KINGDOM_PILES + 4) {
        for (unsigned i = 0; i < KINGDOM_PILES; ++i)
            kingdom[i] = strtoul(argv[6 + i], NULL, 10);
        setup.kingdom = kingdom;
        setup.landscapes = (unsigned)argc - 6 - KINGDOM_PILES;
        for (unsigned i = 0; i < setup.landscapes; ++i)
            landscape[i] = strtoul(argv[6 + KINGDOM_PILES + i], NULL, 10);
        setup.landscape = landscape;
    }
    if (mode == ENCODE_DUMP) {
        setup.players = setup.opening_coins ? setup.opening_coins : 2;
        setup.opening_coins = 0;
        if (setup.players > 6)
            return 1;
    }
    if (mode == SEARCH_OPENING && (setup.opening_coins < 2 || setup.opening_coins > 5))
        return 1;
    return probe(library, mode, &setup);
}
