"""
autoplay_bridge.py

Four simple bots play one complete deal of bridge, printing every hand,
call, card, trick, and the final score.  Redirect stdout to keep a record:

    python autoplay_bridge.py [seed] > bridge_round.txt

Bidding: hi-card-point (HCP) based - open the longest suit with 12+ HCP,
raise partner with support, otherwise pass.  Play: win the trick as cheaply
as possible, duck when partner is already winning.  All actions come from
the engine's legal-action list, so every move is rules-legal.
"""

import sys

from bridge_engine import (
    BridgeGame, CallType, Phase, Seat, Strain, Suit,
)
from play_bridge import hand_lines, print_auction

HCP_VALUES = {14: 4, 13: 3, 12: 2, 11: 1}


# ---------------------------------------------------------------------------
# Hand evaluation
# ---------------------------------------------------------------------------

def hcp(hand):
    return sum(HCP_VALUES.get(c.rank, 0) for c in hand)


def suit_length(hand, suit):
    return sum(1 for c in hand if c.suit == suit)


def longest_suit(hand):
    """Longest suit; ties go to the higher-ranking suit."""
    return max(Suit, key=lambda s: (suit_length(hand, s), s))


# ---------------------------------------------------------------------------
# Bidding bot
# ---------------------------------------------------------------------------

def partner_suit_bid(auction, seat):
    """The last suit (non-NT) bid made by seat's partner, or None."""
    for caller, call in reversed(auction.calls):
        if caller is seat.partner and call.is_bid \
                and call.strain is not Strain.NOTRUMP:
            return call
    return None


def has_bid(auction, seat):
    return any(caller is seat and call.is_bid
               for caller, call in auction.calls)


def choose_call(game, seat):
    """Pick a call for `seat` and a short explanation of it."""
    legal = game.legal_actions()
    hand = game.hands[seat]
    points = hcp(hand)
    by_key = {(c.level, c.strain): c for c in legal if c.is_bid}
    pass_call = next(c for c in legal if c.type is CallType.PASS)

    def cheapest_bid_of(strain, max_level):
        for level in range(1, max_level + 1):
            bid = by_key.get((level, strain))
            if bid is not None:
                return bid
        return None

    # Raise partner's suit with 3+ card support and a fitting point range.
    partner = partner_suit_bid(game.auction, seat)
    if partner is not None and points >= 6 \
            and suit_length(hand, Suit(partner.strain)) >= 3:
        max_level = 2 if points < 10 else (3 if points < 13 else 4)
        bid = cheapest_bid_of(partner.strain, max_level)
        if bid is not None:
            return bid, "%d HCP, %d-card support for partner's %s" % (
                points, suit_length(hand, Suit(partner.strain)),
                Suit(partner.strain))

    # Open / overcall the longest suit with opening strength.
    if not has_bid(game.auction, seat) and points >= 12:
        suit = longest_suit(hand)
        max_level = 3 if points >= 16 else 2
        bid = cheapest_bid_of(Strain(suit), max_level)
        if bid is not None:
            return bid, "%d HCP, %d %s" % (
                points, suit_length(hand, suit), suit)

    return pass_call, "%d HCP" % points


# ---------------------------------------------------------------------------
# Card-play bot
# ---------------------------------------------------------------------------

def trick_strength(play, led, card):
    if play.trump is not None and card.suit == play.trump:
        return (2, card.rank)
    if card.suit == led:
        return (1, card.rank)
    return (0, card.rank)


def choose_card(play, seat):
    legal = play.legal_plays()
    if not play.current_trick:
        # Lead low from the longest non-trump suit (trumps as a last resort).
        suits = sorted(Suit, key=lambda s: (s == play.trump,
                                            -suit_length(play.hands[seat], s)))
        for suit in suits:
            cards = [c for c in legal if c.suit == suit]
            if cards:
                return min(cards, key=lambda c: c.rank)
        return min(legal, key=lambda c: c.rank)

    led = play.current_trick[0][1].suit
    winner_seat, winner_card = max(
        play.current_trick,
        key=lambda item: trick_strength(play, led, item[1]))
    if winner_seat is seat.partner:
        # Partner has the trick: throw the cheapest card (non-trump first).
        return min(legal, key=lambda c: (c.suit == play.trump, c.rank))
    beats = [c for c in legal
             if trick_strength(play, led, c) >
             trick_strength(play, led, winner_card)]
    if beats:
        return min(beats, key=lambda c: c.rank)
    return min(legal, key=lambda c: (c.suit == play.trump, c.rank))


# ---------------------------------------------------------------------------
# Driving one deal
# ---------------------------------------------------------------------------

def run_deal(seed):
    game = BridgeGame(dealer=Seat.NORTH, seed=seed)

    print("=================== THE DEAL ====================")
    print("Dealer: %s.  Vulnerability: none.  Seed: %s." % (game.dealer, seed))
    for seat in Seat:
        print("\n%s (%d HCP):" % (seat, hcp(game.hands[seat])))
        for line in hand_lines(game.hands[seat]):
            print(line)

    print("\n=================== BIDDING =====================")
    while game.phase is Phase.BIDDING:
        seat = game.to_act
        call, reason = choose_call(game, seat)
        print("%-5s : %-5s (%s)" % (seat, call, reason))
        game.act(call)
    print("\nFinal auction:")
    print_auction(game.auction)

    if game.auction.passed_out:
        print_result(game)
        return

    play = game.play
    contract = play.contract
    print("\n==================== PLAY =======================")
    print("Contract: %s%s" % (
        contract, " (no trump)" if play.trump is None
        else " (trumps: %s)" % play.trump))
    print("%s is dummy; %s leads." % (play.dummy, play.to_act))

    while game.phase is Phase.PLAY:
        if not play.current_trick:
            print("\nTrick %d (%s leads):" % (
                len(play.completed_tricks) + 1, play.to_act))
        seat = game.to_act
        card = choose_card(play, seat)
        print("  %-5s plays %s" % (seat, card))
        game.act(card)
        if not play.current_trick and play.completed_tricks:
            trick, winner = play.completed_tricks[-1]
            print("  -> won by %s   (tricks: N/S %d, E/W %d)" % (
                winner, play.tricks_won[0], play.tricks_won[1]))

    print_result(game)


def print_result(game):
    res = game.result()
    print("\n=================== RESULT ======================")
    if res["passed_out"]:
        print("All four players passed - no contract, no score.")
        return
    contract = res["contract"]
    diff = res["declarer_tricks"] - contract.tricks_needed
    outcome = ("made +%d" % diff if diff > 0
               else "made exactly" if diff == 0
               else "down %d" % -diff)
    print("Contract %s: took %d of the %d tricks needed - %s." % (
        contract, res["declarer_tricks"], contract.tricks_needed, outcome))
    print("Score:  N/S %+d   E/W %+d" % (res["score_ns"], res["score_ew"]))


def main(argv):
    seed = 1
    if len(argv) > 1:
        try:
            seed = int(argv[1])
        except ValueError:
            print("usage: python autoplay_bridge.py [integer seed]")
            return 2
    run_deal(seed)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
