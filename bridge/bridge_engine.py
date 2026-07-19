"""
bridge_engine.py

A rules engine for a single deal of contract bridge.

Enforces:
  * dealing (four hands of 13 cards)
  * the auction: rotation, bid ordering, when double/redouble are legal,
    auction end, contract and declarer determination
  * the card play: turn order, following suit, trumps, trick winners
  * duplicate-style scoring of the final result

The engine is UI-agnostic: it never prints or reads input.  Illegal actions
raise IllegalCall / IllegalPlay, and `legal_calls()` / `legal_plays()`
enumerate every action the player to act is currently allowed to make.
"""

import random
from dataclasses import dataclass
from enum import Enum, IntEnum


# ---------------------------------------------------------------------------
# Basic types
# ---------------------------------------------------------------------------

class Seat(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3

    @property
    def abbrev(self):
        return "NESW"[self]

    @property
    def next(self):
        """Player to the left (bridge rotates clockwise N-E-S-W)."""
        return Seat((self + 1) % 4)

    @property
    def partner(self):
        return Seat((self + 2) % 4)

    @property
    def side(self):
        """0 for North/South, 1 for East/West."""
        return self % 2

    def __str__(self):
        return self.name.capitalize()


SIDE_NAMES = {0: "N/S", 1: "E/W"}


class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

    @property
    def letter(self):
        return "CDHS"[self]

    def __str__(self):
        return self.name.capitalize()


class Strain(IntEnum):
    """What a bid names: a trump suit or notrump.  Order = bidding rank."""
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3
    NOTRUMP = 4

    @property
    def abbrev(self):
        return ["C", "D", "H", "S", "NT"][self]


RANK_TO_STR = {11: "J", 12: "Q", 13: "K", 14: "A"}
STR_TO_RANK = {v: k for k, v in RANK_TO_STR.items()}


def rank_str(rank):
    return RANK_TO_STR.get(rank, str(rank))


@dataclass(frozen=True, order=True)
class Card:
    suit: Suit
    rank: int  # 2..14 (11=J, 12=Q, 13=K, 14=A)

    def __post_init__(self):
        if not 2 <= self.rank <= 14:
            raise ValueError("rank must be 2..14, got %r" % (self.rank,))

    def __str__(self):
        return rank_str(self.rank) + self.suit.letter


def full_deck():
    return [Card(suit, rank) for suit in Suit for rank in range(2, 15)]


def deal_hands(seed=None):
    """Deal the 52 cards into four sorted hands, keyed by Seat."""
    deck = full_deck()
    random.Random(seed).shuffle(deck)
    hands = {}
    for i, seat in enumerate(Seat):
        hand = deck[i * 13:(i + 1) * 13]
        hand.sort(key=lambda c: (c.suit, c.rank), reverse=True)
        hands[seat] = hand
    return hands


# ---------------------------------------------------------------------------
# Calls (auction actions)
# ---------------------------------------------------------------------------

class CallType(Enum):
    PASS = "pass"
    BID = "bid"
    DOUBLE = "double"
    REDOUBLE = "redouble"


@dataclass(frozen=True)
class Call:
    type: CallType
    level: int = 0        # 1..7, only for bids
    strain: Strain = None  # only for bids

    @staticmethod
    def pass_():
        return Call(CallType.PASS)

    @staticmethod
    def double():
        return Call(CallType.DOUBLE)

    @staticmethod
    def redouble():
        return Call(CallType.REDOUBLE)

    @staticmethod
    def bid(level, strain):
        if not 1 <= level <= 7:
            raise ValueError("bid level must be 1..7")
        return Call(CallType.BID, level, Strain(strain))

    @property
    def is_bid(self):
        return self.type is CallType.BID

    def bid_key(self):
        """Sort key for comparing bids: higher key outbids lower."""
        return (self.level, self.strain)

    def __str__(self):
        if self.type is CallType.PASS:
            return "Pass"
        if self.type is CallType.DOUBLE:
            return "Dbl"
        if self.type is CallType.REDOUBLE:
            return "Rdbl"
        return "%d%s" % (self.level, self.strain.abbrev)


ALL_BIDS = [Call.bid(level, strain) for level in range(1, 8) for strain in Strain]


class IllegalCall(Exception):
    pass


class IllegalPlay(Exception):
    pass


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Contract:
    level: int
    strain: Strain
    doubled: int  # 0 = undoubled, 1 = doubled, 2 = redoubled
    declarer: Seat

    @property
    def tricks_needed(self):
        return 6 + self.level

    def __str__(self):
        s = "%d%s" % (self.level, self.strain.abbrev)
        if self.doubled == 1:
            s += "X"
        elif self.doubled == 2:
            s += "XX"
        return "%s by %s" % (s, self.declarer)


# ---------------------------------------------------------------------------
# The auction
# ---------------------------------------------------------------------------

class Auction:
    """Enforces every rule of the bidding phase."""

    def __init__(self, dealer):
        self.dealer = Seat(dealer)
        self.calls = []  # list of (Seat, Call), in order

    # -- state queries ------------------------------------------------------

    @property
    def to_act(self):
        if self.is_over:
            return None
        return Seat((self.dealer + len(self.calls)) % 4)

    @property
    def is_over(self):
        n = len(self.calls)
        if n == 4 and all(c.type is CallType.PASS for _, c in self.calls):
            return True  # passed out
        if n >= 4:
            has_bid = any(c.is_bid for _, c in self.calls)
            last_three_pass = all(
                c.type is CallType.PASS for _, c in self.calls[-3:]
            )
            return has_bid and last_three_pass
        return False

    @property
    def passed_out(self):
        return self.is_over and not any(c.is_bid for _, c in self.calls)

    def _last_bid(self):
        """(seat, call) of the most recent bid, or None."""
        for seat, call in reversed(self.calls):
            if call.is_bid:
                return seat, call
        return None

    def _last_nonpass(self):
        """(seat, call) of the most recent non-pass call, or None."""
        for seat, call in reversed(self.calls):
            if call.type is not CallType.PASS:
                return seat, call
        return None

    # -- legality -----------------------------------------------------------

    def legal_calls(self):
        """All calls the player to act may legally make right now."""
        if self.is_over:
            return []
        actor = self.to_act
        legal = [Call.pass_()]

        last_bid = self._last_bid()
        min_key = last_bid[1].bid_key() if last_bid else (0, -1)
        legal.extend(b for b in ALL_BIDS if b.bid_key() > min_key)

        last = self._last_nonpass()
        if last is not None:
            seat, call = last
            opponent = seat.side != actor.side
            if call.is_bid and opponent:
                legal.append(Call.double())
            elif call.type is CallType.DOUBLE and opponent:
                legal.append(Call.redouble())
        return legal

    def why_illegal(self, call):
        """Return a reason string if `call` is illegal now, else None."""
        if self.is_over:
            return "the auction is over"
        if call.type is CallType.PASS:
            return None
        if call.is_bid:
            last_bid = self._last_bid()
            if last_bid and call.bid_key() <= last_bid[1].bid_key():
                return "%s does not outrank the previous bid %s" % (call, last_bid[1])
            return None
        last = self._last_nonpass()
        if call.type is CallType.DOUBLE:
            if last is None or not last[1].is_bid:
                return "there is no bid to double"
            if last[0].side == self.to_act.side:
                return "you cannot double your own side's bid"
            return None
        if call.type is CallType.REDOUBLE:
            if last is None or last[1].type is not CallType.DOUBLE:
                return "there is no double to redouble"
            if last[0].side == self.to_act.side:
                return "you cannot redouble your own side's double"
            return None
        return "unknown call"

    # -- actions ------------------------------------------------------------

    def make_call(self, call):
        reason = self.why_illegal(call)
        if reason is not None:
            raise IllegalCall("Illegal call %s: %s" % (call, reason))
        self.calls.append((self.to_act, call))

    # -- result -------------------------------------------------------------

    def contract(self):
        """The final Contract, or None if not over / passed out."""
        if not self.is_over or self.passed_out:
            return None
        bid_seat, final_bid = self._last_bid()
        side = bid_seat.side

        # Doubling status: doubles/redoubles made after the final bid.
        doubled = 0
        idx = max(i for i, (_, c) in enumerate(self.calls) if c.is_bid)
        for _, call in self.calls[idx + 1:]:
            if call.type is CallType.DOUBLE:
                doubled = 1
            elif call.type is CallType.REDOUBLE:
                doubled = 2

        # Declarer: first member of the winning side to bid the final strain.
        declarer = next(
            seat for seat, call in self.calls
            if call.is_bid and call.strain == final_bid.strain
            and seat.side == side
        )
        return Contract(final_bid.level, final_bid.strain, doubled, declarer)


# ---------------------------------------------------------------------------
# The play of the hand
# ---------------------------------------------------------------------------

class Play:
    """Enforces every rule of the trick-taking phase."""

    def __init__(self, contract, hands):
        self.contract = contract
        self.trump = (None if contract.strain is Strain.NOTRUMP
                      else Suit(contract.strain))
        self.hands = {seat: list(cards) for seat, cards in hands.items()}
        self.leader = contract.declarer.next  # opening lead: declarer's LHO
        self.current_trick = []               # list of (Seat, Card)
        self.completed_tricks = []            # list of (trick, winner Seat)
        self.tricks_won = {0: 0, 1: 0}        # by side

    @property
    def dummy(self):
        return self.contract.declarer.partner

    @property
    def is_over(self):
        return len(self.completed_tricks) == 13

    @property
    def to_act(self):
        if self.is_over:
            return None
        if not self.current_trick:
            return self.leader
        return self.current_trick[-1][0].next

    @property
    def opening_lead_made(self):
        return bool(self.current_trick) or bool(self.completed_tricks)

    def legal_plays(self):
        """All cards the player to act may legally play right now."""
        if self.is_over:
            return []
        hand = self.hands[self.to_act]
        if self.current_trick:
            led = self.current_trick[0][1].suit
            follow = [c for c in hand if c.suit == led]
            if follow:
                return follow
        return list(hand)

    def why_illegal(self, card):
        if self.is_over:
            return "the play is over"
        hand = self.hands[self.to_act]
        if card not in hand:
            return "%s does not hold %s" % (self.to_act, card)
        if self.current_trick:
            led = self.current_trick[0][1].suit
            if card.suit != led and any(c.suit == led for c in hand):
                return "must follow suit (%s was led)" % led
        return None

    def play_card(self, card):
        reason = self.why_illegal(card)
        if reason is not None:
            raise IllegalPlay("Illegal play %s: %s" % (card, reason))
        seat = self.to_act
        self.hands[seat].remove(card)
        self.current_trick.append((seat, card))
        if len(self.current_trick) == 4:
            winner = self.trick_winner(self.current_trick)
            self.completed_tricks.append((self.current_trick, winner))
            self.tricks_won[winner.side] += 1
            self.current_trick = []
            self.leader = winner

    def trick_winner(self, trick):
        led = trick[0][1].suit

        def strength(item):
            _, card = item
            if self.trump is not None and card.suit == self.trump:
                return (2, card.rank)
            if card.suit == led:
                return (1, card.rank)
            return (0, card.rank)

        return max(trick, key=strength)[0]

    @property
    def declarer_tricks(self):
        return self.tricks_won[self.contract.declarer.side]


# ---------------------------------------------------------------------------
# Scoring (duplicate style)
# ---------------------------------------------------------------------------

def score_contract(contract, declarer_tricks, vulnerable):
    """Score for declarer's side (negative if the contract went down)."""
    level, strain, doubled = contract.level, contract.strain, contract.doubled
    needed = contract.tricks_needed

    if declarer_tricks < needed:
        return -undertrick_penalty(needed - declarer_tricks, doubled, vulnerable)

    # Trick score for odd tricks bid and made.
    if strain in (Strain.CLUBS, Strain.DIAMONDS):
        trick_score = 20 * level
        over_value = 20
    elif strain in (Strain.HEARTS, Strain.SPADES):
        trick_score = 30 * level
        over_value = 30
    else:  # notrump
        trick_score = 40 + 30 * (level - 1)
        over_value = 30
    trick_score *= (1, 2, 4)[doubled]

    score = trick_score
    score += (500 if vulnerable else 300) if trick_score >= 100 else 50
    if level == 6:
        score += 750 if vulnerable else 500
    elif level == 7:
        score += 1500 if vulnerable else 1000
    if doubled:
        score += 50 * doubled  # "for the insult"

    overtricks = declarer_tricks - needed
    if doubled == 0:
        score += over_value * overtricks
    else:
        score += doubled * (200 if vulnerable else 100) * overtricks
    return score


def undertrick_penalty(down, doubled, vulnerable):
    """Positive penalty for going `down` tricks."""
    if doubled == 0:
        return down * (100 if vulnerable else 50)
    total = 0
    for i in range(1, down + 1):
        if vulnerable:
            total += 200 if i == 1 else 300
        else:
            total += 100 if i == 1 else (200 if i <= 3 else 300)
    return total * (2 if doubled == 2 else 1)


# ---------------------------------------------------------------------------
# A full deal: auction + play + score
# ---------------------------------------------------------------------------

class Phase(Enum):
    BIDDING = "bidding"
    PLAY = "play"
    DONE = "done"


class BridgeGame:
    """One complete deal.  Drives Auction then Play, then scores it.

    vulnerable: (ns_vulnerable, ew_vulnerable)
    """

    def __init__(self, dealer=Seat.NORTH, seed=None, vulnerable=(False, False)):
        self.dealer = Seat(dealer)
        self.vulnerable = tuple(vulnerable)
        self.hands = deal_hands(seed)
        self.original_hands = {s: list(h) for s, h in self.hands.items()}
        self.auction = Auction(self.dealer)
        self.play = None

    @property
    def phase(self):
        if not self.auction.is_over:
            return Phase.BIDDING
        if self.auction.passed_out:
            return Phase.DONE
        if self.play is None or not self.play.is_over:
            return Phase.PLAY
        return Phase.DONE

    @property
    def to_act(self):
        if self.phase is Phase.BIDDING:
            return self.auction.to_act
        if self.phase is Phase.PLAY:
            return self.play.to_act
        return None

    def legal_actions(self):
        if self.phase is Phase.BIDDING:
            return self.auction.legal_calls()
        if self.phase is Phase.PLAY:
            return self.play.legal_plays()
        return []

    def act(self, action):
        """Apply a Call (during bidding) or a Card (during play)."""
        if self.phase is Phase.BIDDING:
            if not isinstance(action, Call):
                raise IllegalCall("expected a Call during the auction")
            self.auction.make_call(action)
            if self.auction.is_over and not self.auction.passed_out:
                self.play = Play(self.auction.contract(), self.hands)
        elif self.phase is Phase.PLAY:
            if not isinstance(action, Card):
                raise IllegalPlay("expected a Card during the play")
            self.play.play_card(action)
        else:
            raise IllegalPlay("the deal is over")

    def result(self):
        """Dict describing the outcome, or None if the deal is not finished."""
        if self.phase is not Phase.DONE:
            return None
        if self.auction.passed_out:
            return {"passed_out": True, "contract": None,
                    "declarer_tricks": None, "score_ns": 0, "score_ew": 0}
        contract = self.play.contract
        tricks = self.play.declarer_tricks
        vul = self.vulnerable[contract.declarer.side]
        score = score_contract(contract, tricks, vul)
        ns = score if contract.declarer.side == 0 else -score
        return {"passed_out": False, "contract": contract,
                "declarer_tricks": tricks, "score_ns": ns, "score_ew": -ns}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test():
    # Known scoring values.
    c = Contract(3, Strain.NOTRUMP, 0, Seat.SOUTH)
    assert score_contract(c, 9, False) == 400
    c = Contract(4, Strain.SPADES, 1, Seat.SOUTH)
    assert score_contract(c, 10, True) == 790
    c = Contract(2, Strain.HEARTS, 1, Seat.SOUTH)
    assert score_contract(c, 5, False) == -500  # down 3 doubled, not vul
    c = Contract(6, Strain.CLUBS, 0, Seat.SOUTH)
    assert score_contract(c, 12, False) == 920
    c = Contract(1, Strain.NOTRUMP, 0, Seat.SOUTH)
    assert score_contract(c, 8, False) == 120
    c = Contract(7, Strain.NOTRUMP, 2, Seat.SOUTH)
    assert score_contract(c, 13, True) == 2980
    assert undertrick_penalty(4, 1, False) == 800

    # Auction rules.
    a = Auction(Seat.NORTH)
    a.make_call(Call.bid(1, Strain.HEARTS))
    for bad in (Call.bid(1, Strain.HEARTS), Call.bid(1, Strain.CLUBS),
                Call.redouble()):
        try:
            a.make_call(bad)
            raise AssertionError("engine accepted illegal call %s" % bad)
        except IllegalCall:
            pass
    a.make_call(Call.double())            # East doubles opponents' bid
    try:
        a.make_call(Call.double())        # South cannot double a double
        raise AssertionError("double of a double accepted")
    except IllegalCall:
        pass
    a.make_call(Call.redouble())          # South redoubles East's double
    a.make_call(Call.pass_())
    a.make_call(Call.pass_())
    a.make_call(Call.pass_())
    assert a.is_over
    contract = a.contract()
    assert str(contract) == "1HXX by North", str(contract)

    # Passed-out auction.
    a = Auction(Seat.WEST)
    for _ in range(4):
        a.make_call(Call.pass_())
    assert a.is_over and a.passed_out and a.contract() is None

    # Random full games: engine must self-consistently reach 13 tricks.
    for seed in range(5):
        rng = random.Random(seed)
        game = BridgeGame(dealer=Seat(seed % 4), seed=seed,
                          vulnerable=(seed % 2 == 0, seed % 3 == 0))
        while game.phase is not Phase.DONE:
            actions = game.legal_actions()
            assert actions, "no legal actions but deal not done"
            if game.phase is Phase.BIDDING:
                # Bias toward passing so auctions terminate quickly.
                action = (actions[0] if rng.random() < 0.7
                          else rng.choice(actions))
            else:
                action = rng.choice(actions)
            game.act(action)
        res = game.result()
        if not res["passed_out"]:
            assert sum(game.play.tricks_won.values()) == 13
            assert res["score_ns"] == -res["score_ew"]
        print("seed %d: %s" % (seed, _describe(res)))
    print("bridge_engine self-test passed")


def _describe(res):
    if res["passed_out"]:
        return "passed out"
    return "%s, %d tricks, N/S %+d" % (
        res["contract"], res["declarer_tricks"], res["score_ns"])


if __name__ == "__main__":
    _self_test()
