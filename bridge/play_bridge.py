"""
play_bridge.py

Hotseat bridge: one person plays all four seats from the terminal.

Every legal action (and only legal actions) is listed with a letter; type the
letter to make that move.  All rules are enforced by bridge_engine.BridgeGame,
which rejects anything illegal.

Usage:
    python play_bridge.py [seed]

At any prompt:  ?     show the options again
                quit  abandon the deal
"""

import string
import sys

from bridge_engine import (
    BridgeGame, IllegalCall, IllegalPlay, Phase, Seat, Suit, rank_str,
)

LETTERS = string.ascii_lowercase + string.ascii_uppercase
DISPLAY_SUITS = [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]


class Quit(Exception):
    pass


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def hand_lines(hand, indent="  "):
    lines = []
    for suit in DISPLAY_SUITS:
        ranks = [rank_str(c.rank) for c in hand if c.suit == suit]
        lines.append("%s%s: %s" % (indent, suit.letter,
                                   " ".join(ranks) if ranks else "-"))
    return lines


def print_hand(seat, hand, note=""):
    print("%s's hand%s:" % (seat, note))
    for line in hand_lines(hand):
        print(line)


def print_auction(auction):
    print("  %-7s %-7s %-7s %-7s" % ("North", "East", "South", "West"))
    cells = [""] * int(auction.dealer)  # pad columns before the dealer
    cells += [str(call) for _, call in auction.calls]
    if not auction.is_over:
        cells.append("?")
    for i in range(0, len(cells), 4):
        row = cells[i:i + 4]
        print("  " + " ".join("%-7s" % c for c in row))


def print_menu(pairs):
    parts = ["%s:%s" % (letter, option) for letter, option in pairs]
    width = max(len(p) for p in parts) + 2
    per_line = max(1, 72 // width)
    for i in range(0, len(parts), per_line):
        print("  " + "".join(p.ljust(width) for p in parts[i:i + per_line]))
    if len(pairs) > 26:
        print("  (more than 26 options - letters are case-sensitive)")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def choose(prompt, options):
    """Show lettered options, return the chosen option object."""
    pairs = [(LETTERS[i], opt) for i, opt in enumerate(options)]
    print(prompt)
    print_menu(pairs)
    lookup = dict(pairs)
    while True:
        try:
            raw = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            raise Quit()
        if raw.lower() == "quit":
            raise Quit()
        if raw == "?":
            print(prompt)
            print_menu(pairs)
            continue
        if raw in lookup:
            return lookup[raw]
        if len(pairs) <= 26 and raw.lower() in lookup:
            return lookup[raw.lower()]
        print("  '%s' is not one of the listed letters (? to relist)." % raw)


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

def run_auction(game):
    print("\n================ BIDDING ================")
    while game.phase is Phase.BIDDING:
        seat = game.to_act
        print()
        print_auction(game.auction)
        print()
        print_hand(seat, game.hands[seat])
        calls = game.legal_actions()
        try:
            game.act(choose("%s to call:" % seat, calls))
        except IllegalCall as exc:  # engine backstop; menu is legal-only
            print("  Engine refused: %s" % exc)
    print()
    print_auction(game.auction)


def run_play(game):
    play = game.play
    contract = play.contract
    print("\n================= PLAY ==================")
    print("Contract: %s%s" % (contract, trump_note(play)))
    print("%s is dummy; %s leads." % (play.dummy, play.to_act))

    while game.phase is Phase.PLAY:
        seat = game.to_act
        tricks_before = len(play.completed_tricks)
        print()
        print("Tricks:  N/S %d   E/W %d" % (play.tricks_won[0],
                                            play.tricks_won[1]))
        if play.current_trick:
            print("Current trick: " +
                  "  ".join("%s:%s" % (s.abbrev, c)
                            for s, c in play.current_trick))
        else:
            print("%s leads the next trick." % seat)
        if play.opening_lead_made and seat is not play.dummy:
            print_hand(play.dummy, play.hands[play.dummy], " (dummy, exposed)")
        note = " (dummy - declarer %s chooses)" % contract.declarer \
            if seat is play.dummy else ""
        print_hand(seat, play.hands[seat], note)
        cards = game.legal_actions()
        try:
            game.act(choose("%s to play:" % seat, cards))
        except IllegalPlay as exc:  # engine backstop; menu is legal-only
            print("  Engine refused: %s" % exc)
        if len(play.completed_tricks) > tricks_before:
            trick, winner = play.completed_tricks[-1]
            print("  Trick %d: %s  ->  won by %s" % (
                len(play.completed_tricks),
                "  ".join("%s:%s" % (s.abbrev, c) for s, c in trick),
                winner))


def trump_note(play):
    return " (no trump)" if play.trump is None \
        else " (trumps: %s)" % play.trump


def print_result(game):
    res = game.result()
    print("\n================ RESULT =================")
    if res["passed_out"]:
        print("All four players passed - the deal is passed out. No score.")
        return
    contract = res["contract"]
    tricks = res["declarer_tricks"]
    diff = tricks - contract.tricks_needed
    if diff >= 0:
        outcome = "made" + (" +%d" % diff if diff else " exactly")
    else:
        outcome = "down %d" % -diff
    vul = game.vulnerable[contract.declarer.side]
    print("Contract %s: took %d tricks - %s%s." % (
        contract, tricks, outcome, " (vulnerable)" if vul else ""))
    print("Score:  N/S %+d   E/W %+d" % (res["score_ns"], res["score_ew"]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv):
    seed = None
    if len(argv) > 1:
        try:
            seed = int(argv[1])
        except ValueError:
            print("usage: python play_bridge.py [integer seed]")
            return 2

    print("Contract bridge - one keyboard, four seats.")
    print("Type the letter of a move; ? relists options; quit exits.")
    print()
    try:
        vul = choose("Vulnerability:", ["None", "N/S only", "E/W only", "Both"])
        dealer = choose("Dealer:", list(Seat))
    except Quit:
        print("Bye.")
        return 0

    vulnerable = {"None": (False, False), "N/S only": (True, False),
                  "E/W only": (False, True), "Both": (True, True)}[vul]
    game = BridgeGame(dealer=dealer, seed=seed, vulnerable=vulnerable)
    print("\nDealer: %s.  Vulnerability: %s.%s" % (
        dealer, vul, "  (seed %d)" % seed if seed is not None else ""))

    try:
        run_auction(game)
        if game.auction.passed_out:
            print_result(game)
            return 0
        run_play(game)
        print_result(game)
    except Quit:
        print("\nDeal abandoned. Bye.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
