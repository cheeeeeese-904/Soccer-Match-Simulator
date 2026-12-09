"""Commentary templates (section 40 of the blueprint).

Named-variant sentence pools.  Each template uses the same binding context:

    player   - player name or "They"
    team     - full team name
    mtm      - (matched to) human team label for match reporting
    assist   - assist player (may be empty)
    xg       - float 0..1
    other    - opponent name
    score    - current 0-0 style scoreline
    shot     - shot type word (header / effort / strike)
    zone     - descriptive zone text
"""

GOAL_POOL = [
    "{player} scores for {team}! The {shot} beats the keeper - {score}.",
    "GOAL for {team}! {player} with a {shot} makes it {score}.",
    "{player} finds the far corner! {score} to {team}.",
    "What a strike by {player}! The {shot} flies in - {score} to {team}.",
    "{player} converts for {team}, for {score}.",
    "A golden moment! {player} makes it {score} for {team}.",
]

# Own goals carry the *benefiting* side in ``team`` and the defender who put
# it through his own net in ``player`` - so these templates must not read as
# if the named player scored for ``team``.
OWN_GOAL_POOL = [
    "OWN GOAL! {player} turns it into his own net - {score} to {team}.",
    "Disaster for {other}! {player} deflects it past his own keeper - {score} to {team}.",
    "An own goal by {player} hands {team} a {score} scoreline.",
]

GOAL_WITH_ASSIST = [
    "{assist} set it up on a plate; {player} finishes - {score}.",
    "Beautiful move, finished by {player} after {assist}'s pass - {score}.",
    "{team} carve {other} open and {player} taps in {assist}'s delivery - {score}.",
]

GOAL_MINUTES_SHIFT = {
    0: "the earliest possible start",
    89: "the dying seconds",
}

PENALTY_AWARD_POOL = [
    "{team} get a penalty! Replays show contact inside the area.",
    "PENALTY to {team} - the referee points to the spot.",
]

PENALTY_GOAL_POOL = [
    "{player} keeps his nerve from twelve yards - {score}.",
    "Cool as you like, {player} sends the keeper the wrong way - {score}.",
]

PENALTY_MISS_POOL = [
    "{player} blazes the penalty over! Still {score}.",
    "The keeper guesses right and {player} fires wide! {score}.",
]

PENALTY_SAVED_POOL = [
    "SAVED! A stunning stop to deny {player} - {score}.",
]

CARD_YELLOW_POOL = [
    "{player} is booked for {team} - that was a cynical one.",
    "Yellow card to {player}. The referee has had enough.",
]

CARD_RED_POOL = [
    "RED CARD! {player} is sent off for {team} - they are down to ten men.",
    "That's a straight red for {player}! {team} face the final stretch shorthanded.",
]

VAR_GOAL_POOL = [
    "VAR rules the goal OUT for {team} - handball in the buildup.",
    "The ref checks the screen… goal disallowed! VAR flags an offside against {team}.",
]

VAR_PENALTY_POOL = [
    "VAR overturns the penalty - the initial contact was outside the area.",
]

VAR_STANDING_POOL = [
    "The goal stands! VAR found no clear and obvious error.",
]

SAVE_BIG_POOL = [
    "HUGE SAVE! The keeper denies {player} from close range.",
    "Brilliant reaction from the keeper to keep out {player}'s {shot}.",
]

POST_POOL = [
    "OFF THE POST! {player} rattles the woodwork for {team} - {score}.",
    "So close! {player}'s {shot} cannons off the post.",
]

MISS_BIG_POOL = [
    "Unbelievable miss from {player}! It looked easier to score - still {score}.",
    "{player} should do better! A golden chance goes begging.",
]

INJURY_POOL = [
    "{player} is down in pain - the physios are on. {team} may need a change.",
]

SUBSTITUTION_POOL = [
    "{team} make a change: {player} comes on for {assist}.",
    "Fresh legs for {team}: {player} replaces {assist}.",
    "{player} is on for {team} - {assist} makes way.",
]

OFFSIDE_POOL = [
    "Flag up! {player} was caught offside for {team}.",
]

CORNER_POOL = [
    "Corner for {team} - {player} swings it in.",
]

THROUGH_BALL_POOL = [
    "{player} slips a lovely ball through for {team}!",
]

CROSS_BIG_POOL = [
    "{player} whips a dangerous cross in for {team}.",
]

HALF_TIME_POOL = [
    "Half-time: {score}. {team} will feel they should be ahead on the play.",
    "Half-time: {score}. Evenly poised.",
]

IMMINENT_CLOSE_POOL = [
    "The board shows minimal stoppage - {team} have it to hold.",
    "Not long now. {score}.",
]