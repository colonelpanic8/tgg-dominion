#include <stddef.h>
#include <stdint.h>

extern void *dlsym(void *, const char *);
extern int printf(const char *, ...);
extern int puts(const char *);
extern int fflush(void *);
extern void *memcpy(void *, const void *, size_t);
extern char *fgets(char *, int, void *);
extern unsigned long strtoul(const char *, char **, int);
extern void *stdin;

enum { CARD_LIMIT = 800, SEAT = 1, FIRST_SUPPLY = 7, LAST_SUPPLY = 32 };

static uint32_t word(const uint8_t *bytes, unsigned offset)
{
    uint32_t value;
    memcpy(&value, bytes + offset, sizeof(value));
    return value;
}

static const char *choice_name(unsigned hint)
{
    switch (hint) {
    case 1: return "Play Actions";
    case 2: return "Play Treasures or buy";
    case 3: return "Buy";
    case 4: return "React";
    case 5: return "Discard";
    case 7: return "Trash";
    case 9: return "Trash";
    case 12: return "Gain";
    case 14: return "Put onto deck";
    default: return "Choose";
    }
}

static void print_supply(void *library, uint8_t *game, const char *const *names)
{
    const uint8_t *(*pile_at)(void *, int) = dlsym(library, "_Z12DomBoardPileR7DomGamei");
    if (!pile_at)
        return;
    printf("Supply:");
    for (int i = FIRST_SUPPLY; i <= LAST_SUPPLY; ++i) {
        const uint8_t *pile = pile_at(game, i);
        unsigned card = word(pile, 0);
        if (!card || card >= 0x220 || !names[card])
            continue;
        unsigned count = 0;
        for (unsigned id = word(pile, 8); id && id < CARD_LIMIT && count < CARD_LIMIT;
             id = word(game, 0x1aa4 + id * 100))
            ++count;
        printf(" %s(%u)", names[card], count);
    }
    puts("");
}

int native_seat(void *library, uint8_t *game, uint8_t *yield)
{
    int (*catalog)(int, const uint8_t **) =
        dlsym(library, "_Z9DomExpGet12DomExpansionRPK10DomCardDef");
    int (*hand)(void *, int, int, unsigned *) =
        dlsym(library, "_Z10CardsWhereRK7DomGame9PlayerWho8DomWhereP6CardID");
    unsigned (*card_what)(void *, unsigned) = dlsym(library, "_Z8CardWhatRK7DomGame6CardID");
    unsigned (*ability_source)(void *, unsigned) =
        dlsym(library, "_Z13AbilitySourceRK7DomGame9AbilityID");
    if (!catalog || !hand || !card_what || !ability_source)
        return -1;

    const char *names[0x220] = {0};
    for (int expansion = 1; expansion <= 2; ++expansion) {
        const uint8_t *entry;
        int count = catalog(expansion, &entry);
        for (int i = 0; i < count; ++i, entry += 0x698) {
            unsigned card = word(entry, 0x8c);
            if (card < 0x220)
                memcpy(&names[card], entry + 0x58, sizeof(names[card]));
        }
    }
    unsigned options = word(yield, 0x6c);
    unsigned kind = word(yield, 4);
    if (options > CARD_LIMIT || (kind != 1 && kind != 2 && kind != 6)) {
        printf("Unsupported native choice kind %u with %u options\n", kind, options);
        return -1;
    }
    unsigned maximum = word(yield, 0x5c);
    unsigned minimum = word(yield, 0x60);
    if (maximum > options)
        maximum = options;
    if (minimum > maximum)
        return -1;

    unsigned cards[CARD_LIMIT];
    int n_hand = hand(game, SEAT, 0x3ea, cards);
    puts("");
    printf("Your hand:");
    for (int i = 0; i < n_hand; ++i) {
        unsigned name = card_what(game, cards[i]);
        if (name < 0x220 && names[name])
            printf(" %s", names[name]);
    }
    puts("");
    print_supply(library, game, names);
    printf("%s (%u–%u):", choice_name(word(yield, 0x40)), minimum, maximum);
    for (unsigned i = 0; i < options; ++i) {
        unsigned id = word(yield, 0x70 + i * 4);
        unsigned name = kind == 6 ? ability_source(game, id) : card_what(game, id);
        const char *location = "";
        unsigned physical = id & 0xffff;
        if (kind != 6 && physical < CARD_LIMIT) {
            unsigned zone = word(game, 0x1a50 + physical * 100);
            if (zone >= FIRST_SUPPLY && zone <= LAST_SUPPLY)
                location = " (Supply)";
        }
        printf(" %u=%s%s", i + 1, name < 0x220 && names[name] ? names[name] : "special", location);
    }
    puts("");

    char line[4096];
    unsigned selected[CARD_LIMIT];
    for (;;) {
        printf("Enter option numbers, or q to quit: ");
        fflush(NULL);
        if (!fgets(line, sizeof(line), stdin) || line[0] == 'q')
            return 0;
        unsigned count = 0;
        char *cursor = line;
        while (*cursor == ' ' || *cursor == '\t')
            ++cursor;
        while (*cursor && *cursor != '\n' && count < maximum) {
            char *end;
            unsigned long index = strtoul(cursor, &end, 10);
            if (end == cursor || !index || index > options)
                break;
            unsigned i = 0;
            while (i < count && selected[i] != index - 1)
                ++i;
            if (i != count)
                break;
            selected[count++] = (unsigned)index - 1;
            cursor = end;
            while (*cursor == ' ' || *cursor == '\t')
                ++cursor;
        }
        if (count >= minimum && (*cursor == '\n' || !*cursor)) {
            for (unsigned i = 0; i < count; ++i)
                cards[i] = word(yield, 0x70 + selected[i] * 4);
            memcpy(yield + 0x70, cards, count * sizeof(*cards));
            memcpy(yield + 0x6c, &count, sizeof(count));
            return 1;
        }
        puts("Choose distinct numbers within the range shown.");
    }
}
