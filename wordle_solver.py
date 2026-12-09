#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WORDLE SOLVER -- the best one you'll actually use
==================================================
An information-theoretic Wordle solver using the official New York Times
dictionary: 2309 possible answers and 12947 legal guesses.

Strategy
--------
Greedy minimisation of a *depth score* -- the sum over feedback buckets of
bucket_size x depth(bucket_size), where depth(c) approximates the expected
number of remaining guesses for a bucket of c candidates.  This is a direct
proxy for the total guesses still needed, and because a bucket of size 1
(a winning guess) contributes 0, guesses that could be the answer are
naturally preferred.  The search space is the FULL legal-guess dictionary,
which includes non-answer "fishing" guesses that are often far better than
any answer guess.  On the official answer list this policy averages ~3.6
guesses and essentially never needs more than 5.

The optimal opener (REAST) and the optimal turn-2 replies to it are
precomputed (embedded) so the expensive part of the game is instant;
everything after that is cheap and computed lazily.

Usage
-----
    python wordle_solver.py                  graphical board (default; click tiles to colour)
    python wordle_solver.py --cli            interactive console solving
    python wordle_solver.py --benchmark [N]  simulate N random games (default 50)
    python wordle_solver.py --hard           constrain guesses like Wordle Hard Mode
    python wordle_solver.py --no-color       disable ANSI colours
    python wordle_solver.py --bake           (developer) recompute embedded tables

Feedback entry
--------------
For each guess you type the word then the colours, e.g.   raise yggbb
  g / G / 2 / green tile  = green
  y / Y / 1 / yellow tile = yellow
  b / n / w / 0 / black or white tile = gray
"""

import sys
import os
import math
import json
import time
import random
import bisect
from datetime import date

# Recommended first guess.  REAST is the empirically best opener for this
# policy over all 2309 official answers (avg ~3.60, worst 5); the old
# depth-score champion SOARE averages ~3.64.
_OPENER = "reast"

# The real Wordle ran answer #0 ("cigar") on 2021-06-19; the official list
# cycles from there.  Good enough to mirror the daily puzzle.
_DAILY_EPOCH = date(2021, 6, 19)


def _stats_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "wordle_stats.json")


def load_stats():
    fresh = {"wins": 0, "losses": 0, "streak": 0, "best": 0,
             "dist": [0] * 7, "last_daily": ""}
    try:
        with open(_stats_path()) as f:
            data = json.load(f)
        fresh.update({k: v for k, v in data.items() if k in fresh})
    except Exception:
        pass
    return fresh


def save_stats(stats):
    try:
        with open(_stats_path(), "w") as f:
            json.dump(stats, f)
    except Exception:
        pass


def daily_word():
    return ANSWERS[(date.today() - _DAILY_EPOCH).days % len(ANSWERS)]

# =============================================================================
#  EMBEDDED DATA  (populated by --bake; do not edit by hand)
# =============================================================================

# <<<DATA_START>>>
_ANSWER_WORDS = 'aback abase abate abbey abbot abhor abide abled abode abort about above abuse abyss acorn acrid actor acute adage adapt adept admin admit adobe adopt adore adorn adult affix afire afoot afoul after again agape agate agent agile aging aglow agony agree ahead aider aisle alarm album alert algae alibi alien align alike alive allay alley allot allow alloy aloft alone along aloof aloud alpha altar alter amass amaze amber amble amend amiss amity among ample amply amuse angel anger angle angry angst anime ankle annex annoy annul anode antic anvil aorta apart aphid aping apnea apple apply apron aptly arbor ardor arena argue arise armor aroma arose array arrow arson artsy ascot ashen aside askew assay asset atoll atone attic audio audit augur aunty avail avert avian avoid await awake award aware awash awful awoke axial axiom axion azure bacon badge badly bagel baggy baker baler balmy banal banjo barge baron basal basic basil basin basis baste batch bathe baton batty bawdy bayou beach beady beard beast beech beefy befit began begat beget begin begun being belch belie belle belly below bench beret berry berth beset betel bevel bezel bible bicep biddy bigot bilge billy binge bingo biome birch birth bison bitty black blade blame bland blank blare blast blaze bleak bleat bleed bleep blend bless blimp blind blink bliss blitz bloat block bloke blond blood bloom blown bluer bluff blunt blurb blurt blush board boast bobby boney bongo bonus booby boost booth booty booze boozy borax borne bosom bossy botch bough boule bound bowel boxer brace braid brain brake brand brash brass brave bravo brawl brawn bread break breed briar bribe brick bride brief brine bring brink briny brisk broad broil broke brood brook broom broth brown brunt brush brute buddy budge buggy bugle build built bulge bulky bully bunch bunny burly burnt burst bused bushy butch butte buxom buyer bylaw cabal cabby cabin cable cacao cache cacti caddy cadet cagey cairn camel cameo canal candy canny canoe canon caper caput carat cargo carol carry carve caste catch cater catty caulk cause cavil cease cedar cello chafe chaff chain chair chalk champ chant chaos chard charm chart chase chasm cheap cheat check cheek cheer chess chest chick chide chief child chili chill chime china chirp chock choir choke chord chore chose chuck chump chunk churn chute cider cigar cinch circa civic civil clack claim clamp clang clank clash clasp class clean clear cleat cleft clerk click cliff climb cling clink cloak clock clone close cloth cloud clout clove clown cluck clued clump clung coach coast cobra cocoa colon color comet comfy comic comma conch condo conic copse coral corer corny couch cough could count coupe court coven cover covet covey cower coyly crack craft cramp crane crank crash crass crate crave crawl craze crazy creak cream credo creed creek creep creme crepe crept cress crest crick cried crier crime crimp crisp croak crock crone crony crook cross croup crowd crown crude cruel crumb crump crush crust crypt cubic cumin curio curly curry curse curve curvy cutie cyber cycle cynic daddy daily dairy daisy dally dance dandy datum daunt dealt death debar debit debug debut decal decay decor decoy decry defer deign deity delay delta delve demon demur denim dense depot depth derby deter detox deuce devil diary dicey digit dilly dimly diner dingo dingy diode dirge dirty disco ditch ditto ditty diver dizzy dodge dodgy dogma doing dolly donor donut dopey doubt dough dowdy dowel downy dowry dozen draft drain drake drama drank drape drawl drawn dread dream dress dried drier drift drill drink drive droit droll drone drool droop dross drove drown druid drunk dryer dryly duchy dully dummy dumpy dunce dusky dusty dutch duvet dwarf dwell dwelt dying eager eagle early earth easel eaten eater ebony eclat edict edify eerie egret eight eject eking elate elbow elder elect elegy elfin elide elite elope elude email embed ember emcee empty enact endow enema enemy enjoy ennui ensue enter entry envoy epoch epoxy equal equip erase erect erode error erupt essay ester ether ethic ethos etude evade event every evict evoke exact exalt excel exert exile exist expel extol extra exult eying fable facet faint fairy faith false fancy fanny farce fatal fatty fault fauna favor feast fecal feign fella felon femme femur fence feral ferry fetal fetch fetid fetus fever fewer fiber ficus field fiend fiery fifth fifty fight filer filet filly filmy filth final finch finer first fishy fixer fizzy fjord flack flail flair flake flaky flame flank flare flash flask fleck fleet flesh flick flier fling flint flirt float flock flood floor flora floss flour flout flown fluff fluid fluke flume flung flunk flush flute flyer foamy focal focus foggy foist folio folly foray force forge forgo forte forth forty forum found foyer frail frame frank fraud freak freed freer fresh friar fried frill frisk fritz frock frond front frost froth frown froze fruit fudge fugue fully fungi funky funny furor furry fussy fuzzy gaffe gaily gamer gamma gamut gassy gaudy gauge gaunt gauze gavel gawky gayer gayly gazer gecko geeky geese genie genre ghost ghoul giant giddy gipsy girly girth given giver glade gland glare glass glaze gleam glean glide glint gloat globe gloom glory gloss glove glyph gnash gnome godly going golem golly gonad goner goody gooey goofy goose gorge gouge gourd grace grade graft grail grain grand grant grape graph grasp grass grate grave gravy graze great greed green greet grief grill grime grimy grind gripe groan groin groom grope gross group grout grove growl grown gruel gruff grunt guard guava guess guest guide guild guile guilt guise gulch gully gumbo gummy guppy gusto gusty gypsy habit hairy halve handy happy hardy harem harpy harry harsh haste hasty hatch hater haunt haute haven havoc hazel heady heard heart heath heave heavy hedge hefty heist helix hello hence heron hilly hinge hippo hippy hitch hoard hobby hoist holly homer honey honor horde horny horse hotel hotly hound house hovel hover howdy human humid humor humph humus hunch hunky hurry husky hussy hutch hydro hyena hymen hyper icily icing ideal idiom idiot idler idyll igloo iliac image imbue impel imply inane inbox incur index inept inert infer ingot inlay inlet inner input inter intro ionic irate irony islet issue itchy ivory jaunt jazzy jelly jerky jetty jewel jiffy joint joist joker jolly joust judge juice juicy jumbo jumpy junta junto juror kappa karma kayak kebab khaki kinky kiosk kitty knack knave knead kneed kneel knelt knife knock knoll known koala krill label labor laden ladle lager lance lanky lapel lapse large larva lasso latch later lathe latte laugh layer leach leafy leaky leant leapt learn lease leash least leave ledge leech leery lefty legal leggy lemon lemur leper level lever libel liege light liken lilac limbo limit linen liner lingo lipid lithe liver livid llama loamy loath lobby local locus lodge lofty logic login loopy loose lorry loser louse lousy lover lower lowly loyal lucid lucky lumen lumpy lunar lunch lunge lupus lurch lurid lusty lying lymph lyric macaw macho macro madam madly mafia magic magma maize major maker mambo mamma mammy manga mange mango mangy mania manic manly manor maple march marry marsh mason masse match matey mauve maxim maybe mayor mealy meant meaty mecca medal media medic melee melon mercy merge merit merry metal meter metro micro midge midst might milky mimic mince miner minim minor minty minus mirth miser missy mocha modal model modem mogul moist molar moldy money month moody moose moral moron morph mossy motel motif motor motto moult mound mount mourn mouse mouth mover movie mower mucky mucus muddy mulch mummy munch mural murky mushy music musky musty myrrh nadir naive nanny nasal nasty natal naval navel needy neigh nerdy nerve never newer newly nicer niche niece night ninja ninny ninth noble nobly noise noisy nomad noose north nosey notch novel nudge nurse nutty nylon nymph oaken obese occur ocean octal octet odder oddly offal offer often olden older olive ombre omega onion onset opera opine opium optic orbit order organ other otter ought ounce outdo outer outgo ovary ovate overt ovine ovoid owing owner oxide ozone paddy pagan paint paler palsy panel panic pansy papal paper parer parka parry parse party pasta paste pasty patch patio patsy patty pause payee payer peace peach pearl pecan pedal penal pence penne penny perch peril perky pesky pesto petal petty phase phone phony photo piano picky piece piety piggy pilot pinch piney pinky pinto piper pique pitch pithy pivot pixel pixie pizza place plaid plain plait plane plank plant plate plaza plead pleat plied plier pluck plumb plume plump plunk plush poesy point poise poker polar polka polyp pooch poppy porch poser posit posse pouch pound pouty power prank prawn preen press price prick pride pried prime primo print prior prism privy prize probe prone prong proof prose proud prove prowl proxy prude prune psalm pubic pudgy puffy pulpy pulse punch pupil puppy puree purer purge purse pushy putty pygmy quack quail quake qualm quark quart quash quasi queen queer quell query quest queue quick quiet quill quilt quirk quite quota quote quoth rabbi rabid racer radar radii radio rainy raise rajah rally ralph ramen ranch randy range rapid rarer raspy ratio ratty raven rayon razor reach react ready realm rearm rebar rebel rebus rebut recap recur recut reedy refer refit regal rehab reign relax relay relic remit renal renew repay repel reply rerun reset resin retch retro retry reuse revel revue rhino rhyme rider ridge rifle right rigid rigor rinse ripen riper risen riser risky rival river rivet roach roast robin robot rocky rodeo roger rogue roomy roost rotor rouge rough round rouse route rover rowdy rower royal ruddy ruder rugby ruler rumba rumor rupee rural rusty sadly safer saint salad sally salon salsa salty salve salvo sandy saner sappy sassy satin satyr sauce saucy sauna saute savor savoy savvy scald scale scalp scaly scamp scant scare scarf scary scene scent scion scoff scold scone scoop scope score scorn scour scout scowl scram scrap scree screw scrub scrum scuba sedan seedy segue seize semen sense sepia serif serum serve setup seven sever sewer shack shade shady shaft shake shaky shale shall shalt shame shank shape shard share shark sharp shave shawl shear sheen sheep sheer sheet sheik shelf shell shied shift shine shiny shire shirk shirt shoal shock shone shook shoot shore shorn short shout shove shown showy shrew shrub shrug shuck shunt shush shyly siege sieve sight sigma silky silly since sinew singe siren sissy sixth sixty skate skier skiff skill skimp skirt skulk skull skunk slack slain slang slant slash slate sleek sleep sleet slept slice slick slide slime slimy sling slink sloop slope slosh sloth slump slung slunk slurp slush slyly smack small smart smash smear smell smelt smile smirk smite smith smock smoke smoky smote snack snail snake snaky snare snarl sneak sneer snide sniff snipe snoop snore snort snout snowy snuck snuff soapy sober soggy solar solid solve sonar sonic sooth sooty sorry sound south sower space spade spank spare spark spasm spawn speak spear speck speed spell spelt spend spent sperm spice spicy spied spiel spike spiky spill spilt spine spiny spire spite splat split spoil spoke spoof spook spool spoon spore sport spout spray spree sprig spunk spurn spurt squad squat squib stack staff stage staid stain stair stake stale stalk stall stamp stand stank stare stark start stash state stave stead steak steal steam steed steel steep steer stein stern stick stiff still stilt sting stink stint stock stoic stoke stole stomp stone stony stood stool stoop store stork storm story stout stove strap straw stray strip strut stuck study stuff stump stung stunk stunt style suave sugar suing suite sulky sully sumac sunny super surer surge surly sushi swami swamp swarm swash swath swear sweat sweep sweet swell swept swift swill swine swing swirl swish swoon swoop sword swore sworn swung synod syrup tabby table taboo tacit tacky taffy taint taken taker tally talon tamer tango tangy taper tapir tardy tarot taste tasty tatty taunt tawny teach teary tease teddy teeth tempo tenet tenor tense tenth tepee tepid terra terse testy thank theft their theme there these theta thick thief thigh thing think third thong thorn those three threw throb throw thrum thumb thump thyme tiara tibia tidal tiger tight tilde timer timid tipsy titan tithe title toast today toddy token tonal tonga tonic tooth topaz topic torch torso torus total totem touch tough towel tower toxic toxin trace track tract trade trail train trait tramp trash trawl tread treat trend triad trial tribe trice trick tried tripe trite troll troop trope trout trove truce truck truer truly trump trunk truss trust truth tryst tubal tuber tulip tulle tumor tunic turbo tutor twang tweak tweed tweet twice twine twirl twist twixt tying udder ulcer ultra umbra uncle uncut under undid undue unfed unfit unify union unite unity unlit unmet unset untie until unwed unzip upper upset urban urine usage usher using usual usurp utile utter vague valet valid valor value valve vapid vapor vault vaunt vegan venom venue verge verse verso verve vicar video vigil vigor villa vinyl viola viper viral virus visit visor vista vital vivid vixen vocal vodka vogue voice voila vomit voter vouch vowel vying wacky wafer wager wagon waist waive waltz warty waste watch water waver waxen weary weave wedge weedy weigh weird welch welsh whack whale wharf wheat wheel whelp where which whiff while whine whiny whirl whisk white whole whoop whose widen wider widow width wield wight willy wimpy wince winch windy wiser wispy witch witty woken woman women woody wooer wooly woozy wordy world worry worse worst worth would wound woven wrack wrath wreak wreck wrest wring wrist write wrong wrote wrung wryly yacht yearn yeast yield young youth zebra zesty zonal'
_GUESS_WORDS = 'aback abase abate abbey abbot abhor abide abled abode abort about above abuse abyss acorn acrid actor acute adage adapt adept admin admit adobe adopt adore adorn adult affix afire afoot afoul after again agape agate agent agile aging aglow agony agree ahead aider aisle alarm album alert algae alibi alien align alike alive allay alley allot allow alloy aloft alone along aloof aloud alpha altar alter amass amaze amber amble amend amiss amity among ample amply amuse angel anger angle angry angst anime ankle annex annoy annul anode antic anvil aorta apart aphid aping apnea apple apply apron aptly arbor ardor arena argue arise armor aroma arose array arrow arson artsy ascot ashen aside askew assay asset atoll atone attic audio audit augur aunty avail avert avian avoid await awake award aware awash awful awoke axial axiom axion azure bacon badge badly bagel baggy baker baler balmy banal banjo barge baron basal basic basil basin basis baste batch bathe baton batty bawdy bayou beach beady beard beast beech beefy befit began begat beget begin begun being belch belie belle belly below bench beret berry berth beset betel bevel bezel bible bicep biddy bigot bilge billy binge bingo biome birch birth bison bitty black blade blame bland blank blare blast blaze bleak bleat bleed bleep blend bless blimp blind blink bliss blitz bloat block bloke blond blood bloom blown bluer bluff blunt blurb blurt blush board boast bobby boney bongo bonus booby boost booth booty booze boozy borax borne bosom bossy botch bough boule bound bowel boxer brace braid brain brake brand brash brass brave bravo brawl brawn bread break breed briar bribe brick bride brief brine bring brink briny brisk broad broil broke brood brook broom broth brown brunt brush brute buddy budge buggy bugle build built bulge bulky bully bunch bunny burly burnt burst bused bushy butch butte buxom buyer bylaw cabal cabby cabin cable cacao cache cacti caddy cadet cagey cairn camel cameo canal candy canny canoe canon caper caput carat cargo carol carry carve caste catch cater catty caulk cause cavil cease cedar cello chafe chaff chain chair chalk champ chant chaos chard charm chart chase chasm cheap cheat check cheek cheer chess chest chick chide chief child chili chill chime china chirp chock choir choke chord chore chose chuck chump chunk churn chute cider cigar cinch circa civic civil clack claim clamp clang clank clash clasp class clean clear cleat cleft clerk click cliff climb cling clink cloak clock clone close cloth cloud clout clove clown cluck clued clump clung coach coast cobra cocoa colon color comet comfy comic comma conch condo conic copse coral corer corny couch cough could count coupe court coven cover covet covey cower coyly crack craft cramp crane crank crash crass crate crave crawl craze crazy creak cream credo creed creek creep creme crepe crept cress crest crick cried crier crime crimp crisp croak crock crone crony crook cross croup crowd crown crude cruel crumb crump crush crust crypt cubic cumin curio curly curry curse curve curvy cutie cyber cycle cynic daddy daily dairy daisy dally dance dandy datum daunt dealt death debar debit debug debut decal decay decor decoy decry defer deign deity delay delta delve demon demur denim dense depot depth derby deter detox deuce devil diary dicey digit dilly dimly diner dingo dingy diode dirge dirty disco ditch ditto ditty diver dizzy dodge dodgy dogma doing dolly donor donut dopey doubt dough dowdy dowel downy dowry dozen draft drain drake drama drank drape drawl drawn dread dream dress dried drier drift drill drink drive droit droll drone drool droop dross drove drown druid drunk dryer dryly duchy dully dummy dumpy dunce dusky dusty dutch duvet dwarf dwell dwelt dying eager eagle early earth easel eaten eater ebony eclat edict edify eerie egret eight eject eking elate elbow elder elect elegy elfin elide elite elope elude email embed ember emcee empty enact endow enema enemy enjoy ennui ensue enter entry envoy epoch epoxy equal equip erase erect erode error erupt essay ester ether ethic ethos etude evade event every evict evoke exact exalt excel exert exile exist expel extol extra exult eying fable facet faint fairy faith false fancy fanny farce fatal fatty fault fauna favor feast fecal feign fella felon femme femur fence feral ferry fetal fetch fetid fetus fever fewer fiber ficus field fiend fiery fifth fifty fight filer filet filly filmy filth final finch finer first fishy fixer fizzy fjord flack flail flair flake flaky flame flank flare flash flask fleck fleet flesh flick flier fling flint flirt float flock flood floor flora floss flour flout flown fluff fluid fluke flume flung flunk flush flute flyer foamy focal focus foggy foist folio folly foray force forge forgo forte forth forty forum found foyer frail frame frank fraud freak freed freer fresh friar fried frill frisk fritz frock frond front frost froth frown froze fruit fudge fugue fully fungi funky funny furor furry fussy fuzzy gaffe gaily gamer gamma gamut gassy gaudy gauge gaunt gauze gavel gawky gayer gayly gazer gecko geeky geese genie genre ghost ghoul giant giddy gipsy girly girth given giver glade gland glare glass glaze gleam glean glide glint gloat globe gloom glory gloss glove glyph gnash gnome godly going golem golly gonad goner goody gooey goofy goose gorge gouge gourd grace grade graft grail grain grand grant grape graph grasp grass grate grave gravy graze great greed green greet grief grill grime grimy grind gripe groan groin groom grope gross group grout grove growl grown gruel gruff grunt guard guava guess guest guide guild guile guilt guise gulch gully gumbo gummy guppy gusto gusty gypsy habit hairy halve handy happy hardy harem harpy harry harsh haste hasty hatch hater haunt haute haven havoc hazel heady heard heart heath heave heavy hedge hefty heist helix hello hence heron hilly hinge hippo hippy hitch hoard hobby hoist holly homer honey honor horde horny horse hotel hotly hound house hovel hover howdy human humid humor humph humus hunch hunky hurry husky hussy hutch hydro hyena hymen hyper icily icing ideal idiom idiot idler idyll igloo iliac image imbue impel imply inane inbox incur index inept inert infer ingot inlay inlet inner input inter intro ionic irate irony islet issue itchy ivory jaunt jazzy jelly jerky jetty jewel jiffy joint joist joker jolly joust judge juice juicy jumbo jumpy junta junto juror kappa karma kayak kebab khaki kinky kiosk kitty knack knave knead kneed kneel knelt knife knock knoll known koala krill label labor laden ladle lager lance lanky lapel lapse large larva lasso latch later lathe latte laugh layer leach leafy leaky leant leapt learn lease leash least leave ledge leech leery lefty legal leggy lemon lemur leper level lever libel liege light liken lilac limbo limit linen liner lingo lipid lithe liver livid llama loamy loath lobby local locus lodge lofty logic login loopy loose lorry loser louse lousy lover lower lowly loyal lucid lucky lumen lumpy lunar lunch lunge lupus lurch lurid lusty lying lymph lyric macaw macho macro madam madly mafia magic magma maize major maker mambo mamma mammy manga mange mango mangy mania manic manly manor maple march marry marsh mason masse match matey mauve maxim maybe mayor mealy meant meaty mecca medal media medic melee melon mercy merge merit merry metal meter metro micro midge midst might milky mimic mince miner minim minor minty minus mirth miser missy mocha modal model modem mogul moist molar moldy money month moody moose moral moron morph mossy motel motif motor motto moult mound mount mourn mouse mouth mover movie mower mucky mucus muddy mulch mummy munch mural murky mushy music musky musty myrrh nadir naive nanny nasal nasty natal naval navel needy neigh nerdy nerve never newer newly nicer niche niece night ninja ninny ninth noble nobly noise noisy nomad noose north nosey notch novel nudge nurse nutty nylon nymph oaken obese occur ocean octal octet odder oddly offal offer often olden older olive ombre omega onion onset opera opine opium optic orbit order organ other otter ought ounce outdo outer outgo ovary ovate overt ovine ovoid owing owner oxide ozone paddy pagan paint paler palsy panel panic pansy papal paper parer parka parry parse party pasta paste pasty patch patio patsy patty pause payee payer peace peach pearl pecan pedal penal pence penne penny perch peril perky pesky pesto petal petty phase phone phony photo piano picky piece piety piggy pilot pinch piney pinky pinto piper pique pitch pithy pivot pixel pixie pizza place plaid plain plait plane plank plant plate plaza plead pleat plied plier pluck plumb plume plump plunk plush poesy point poise poker polar polka polyp pooch poppy porch poser posit posse pouch pound pouty power prank prawn preen press price prick pride pried prime primo print prior prism privy prize probe prone prong proof prose proud prove prowl proxy prude prune psalm pubic pudgy puffy pulpy pulse punch pupil puppy puree purer purge purse pushy putty pygmy quack quail quake qualm quark quart quash quasi queen queer quell query quest queue quick quiet quill quilt quirk quite quota quote quoth rabbi rabid racer radar radii radio rainy raise rajah rally ralph ramen ranch randy range rapid rarer raspy ratio ratty raven rayon razor reach react ready realm rearm rebar rebel rebus rebut recap recur recut reedy refer refit regal rehab reign relax relay relic remit renal renew repay repel reply rerun reset resin retch retro retry reuse revel revue rhino rhyme rider ridge rifle right rigid rigor rinse ripen riper risen riser risky rival river rivet roach roast robin robot rocky rodeo roger rogue roomy roost rotor rouge rough round rouse route rover rowdy rower royal ruddy ruder rugby ruler rumba rumor rupee rural rusty sadly safer saint salad sally salon salsa salty salve salvo sandy saner sappy sassy satin satyr sauce saucy sauna saute savor savoy savvy scald scale scalp scaly scamp scant scare scarf scary scene scent scion scoff scold scone scoop scope score scorn scour scout scowl scram scrap scree screw scrub scrum scuba sedan seedy segue seize semen sense sepia serif serum serve setup seven sever sewer shack shade shady shaft shake shaky shale shall shalt shame shank shape shard share shark sharp shave shawl shear sheen sheep sheer sheet sheik shelf shell shied shift shine shiny shire shirk shirt shoal shock shone shook shoot shore shorn short shout shove shown showy shrew shrub shrug shuck shunt shush shyly siege sieve sight sigma silky silly since sinew singe siren sissy sixth sixty skate skier skiff skill skimp skirt skulk skull skunk slack slain slang slant slash slate sleek sleep sleet slept slice slick slide slime slimy sling slink sloop slope slosh sloth slump slung slunk slurp slush slyly smack small smart smash smear smell smelt smile smirk smite smith smock smoke smoky smote snack snail snake snaky snare snarl sneak sneer snide sniff snipe snoop snore snort snout snowy snuck snuff soapy sober soggy solar solid solve sonar sonic sooth sooty sorry sound south sower space spade spank spare spark spasm spawn speak spear speck speed spell spelt spend spent sperm spice spicy spied spiel spike spiky spill spilt spine spiny spire spite splat split spoil spoke spoof spook spool spoon spore sport spout spray spree sprig spunk spurn spurt squad squat squib stack staff stage staid stain stair stake stale stalk stall stamp stand stank stare stark start stash state stave stead steak steal steam steed steel steep steer stein stern stick stiff still stilt sting stink stint stock stoic stoke stole stomp stone stony stood stool stoop store stork storm story stout stove strap straw stray strip strut stuck study stuff stump stung stunk stunt style suave sugar suing suite sulky sully sumac sunny super surer surge surly sushi swami swamp swarm swash swath swear sweat sweep sweet swell swept swift swill swine swing swirl swish swoon swoop sword swore sworn swung synod syrup tabby table taboo tacit tacky taffy taint taken taker tally talon tamer tango tangy taper tapir tardy tarot taste tasty tatty taunt tawny teach teary tease teddy teeth tempo tenet tenor tense tenth tepee tepid terra terse testy thank theft their theme there these theta thick thief thigh thing think third thong thorn those three threw throb throw thrum thumb thump thyme tiara tibia tidal tiger tight tilde timer timid tipsy titan tithe title toast today toddy token tonal tonga tonic tooth topaz topic torch torso torus total totem touch tough towel tower toxic toxin trace track tract trade trail train trait tramp trash trawl tread treat trend triad trial tribe trice trick tried tripe trite troll troop trope trout trove truce truck truer truly trump trunk truss trust truth tryst tubal tuber tulip tulle tumor tunic turbo tutor twang tweak tweed tweet twice twine twirl twist twixt tying udder ulcer ultra umbra uncle uncut under undid undue unfed unfit unify union unite unity unlit unmet unset untie until unwed unzip upper upset urban urine usage usher using usual usurp utile utter vague valet valid valor value valve vapid vapor vault vaunt vegan venom venue verge verse verso verve vicar video vigil vigor villa vinyl viola viper viral virus visit visor vista vital vivid vixen vocal vodka vogue voice voila vomit voter vouch vowel vying wacky wafer wager wagon waist waive waltz warty waste watch water waver waxen weary weave wedge weedy weigh weird welch welsh whack whale wharf wheat wheel whelp where which whiff while whine whiny whirl whisk white whole whoop whose widen wider widow width wield wight willy wimpy wince winch windy wiser wispy witch witty woken woman women woody wooer wooly woozy wordy world worry worse worst worth would wound woven wrack wrath wreak wreck wrest wring wrist write wrong wrote wrung wryly yacht yearn yeast yield young youth zebra zesty zonal aahed aalii aargh aarti abaca abaci abacs abaft abaka abamp aband abash abask abaya abbas abbed abbes abcee abeam abear abele abers abets abies abler ables ablet ablow abmho abohm aboil aboma aboon abord abore abram abray abrim abrin abris absey absit abuna abune abuts abuzz abyes abysm acais acari accas accoy acerb acers aceta achar ached aches achoo acids acidy acing acini ackee acker acmes acmic acned acnes acock acold acred acres acros acted actin acton acyls adaws adays adbot addax added adder addio addle adeem adhan adieu adios adits adman admen admix adobo adown adoze adrad adred adsum aduki adunc adust advew adyta adzed adzes aecia aedes aegis aeons aerie aeros aesir afald afara afars afear aflaj afore afrit afros agama agami agars agast agave agaze agene agers agger aggie aggri aggro aggry aghas agila agios agism agist agita aglee aglet agley agloo aglus agmas agoge agone agons agood agria agrin agros agued agues aguna aguti aheap ahent ahigh ahind ahing ahint ahold ahull ahuru aidas aided aides aidoi aidos aiery aigas aight ailed aimed aimer ainee ainga aioli aired airer airns airth airts aitch aitus aiver aiyee aizle ajies ajiva ajuga ajwan akees akela akene aking akita akkas alaap alack alamo aland alane alang alans alant alapa alaps alary alate alays albas albee alcid alcos aldea alder aldol aleck alecs alefs aleft aleph alews aleye alfas algal algas algid algin algor algum alias alifs aline alist aliya alkie alkos alkyd alkyl allee allel allis allod allyl almah almas almeh almes almud almug alods aloed aloes aloha aloin aloos alowe altho altos alula alums alure alvar alway amahs amain amate amaut amban ambit ambos ambry ameba ameer amene amens ament amias amice amici amide amido amids amies amiga amigo amine amino amins amirs amlas amman ammon ammos amnia amnic amnio amoks amole amort amour amove amowt amped ampul amrit amuck amyls anana anata ancho ancle ancon andro anear anele anent angas anglo anigh anile anils anima animi anion anise anker ankhs ankus anlas annal annas annat anoas anole anomy ansae antae antar antas anted antes antis antra antre antsy anura anyon apace apage apaid apayd apays apeak apeek apers apert apery apgar aphis apian apiol apish apism apode apods apoop aport appal appay appel appro appui appuy apres apses apsis apsos apted apter aquae aquas araba araks arame arars arbas arced archi arcos arcus ardeb ardri aread areae areal arear areas areca aredd arede arefy areic arene arepa arere arete arets arett argal argan argil argle argol argon argot argus arhat arias ariel ariki arils ariot arish arked arled arles armed armer armet armil arnas arnut aroba aroha aroid arpas arpen arrah arras arret arris arroz arsed arses arsey arsis artal artel artic artis aruhe arums arval arvee arvos aryls asana ascon ascus asdic ashed ashes ashet asked asker askoi askos aspen asper aspic aspie aspis aspro assai assam asses assez assot aster astir astun asura asway aswim asyla ataps ataxy atigi atilt atimy atlas atman atmas atmos atocs atoke atoks atoms atomy atony atopy atria atrip attap attar atuas audad auger aught aulas aulic auloi aulos aumil aunes aunts aurae aural aurar auras aurei aures auric auris aurum autos auxin avale avant avast avels avens avers avgas avine avion avise aviso avize avows avyze awarn awato awave aways awdls aweel aweto awing awmry awned awner awols awork axels axile axils axing axite axled axles axman axmen axoid axone axons ayahs ayaya ayelp aygre ayins ayont ayres ayrie azans azide azido azine azlon azoic azole azons azote azoth azuki azurn azury azygy azyme azyms baaed baals babas babel babes babka baboo babul babus bacca bacco baccy bacha bachs backs baddy baels baffs baffy bafts baghs bagie bahts bahus bahut bails bairn baisa baith baits baiza baize bajan bajra bajri bajus baked baken bakes bakra balas balds baldy baled bales balks balky balls bally balms baloo balsa balti balun balus bambi banak banco bancs banda bandh bands bandy baned banes bangs bania banks banns bants bantu banty banya bapus barbe barbs barby barca barde bardo bards bardy bared barer bares barfi barfs baric barks barky barms barmy barns barny barps barra barre barro barry barye basan based basen baser bases basho basij basks bason basse bassi basso bassy basta basti basto basts bated bates baths batik batta batts battu bauds bauks baulk baurs bavin bawds bawks bawls bawns bawrs bawty bayed bayer bayes bayle bayts bazar bazoo beads beaks beaky beals beams beamy beano beans beany beare bears beath beats beaty beaus beaut beaux bebop becap becke becks bedad bedel bedes bedew bedim bedye beedi beefs beeps beers beery beets befog begad begar begem begot begum beige beigy beins bekah belah belar belay belee belga bells belon belts bemad bemas bemix bemud bends bendy benes benet benga benis benne benni benny bento bents benty bepat beray beres bergs berko berks berme berms berob beryl besat besaw besee beses besit besom besot besti bests betas beted betes beths betid beton betta betty bever bevor bevue bevvy bewet bewig bezes bezil bezzy bhais bhaji bhang bhats bhels bhoot bhuna bhuts biach biali bialy bibbs bibes biccy bices bided bider bides bidet bidis bidon bield biers biffo biffs biffy bifid bigae biggs biggy bigha bight bigly bigos bijou biked biker bikes bikie bilbo bilby biled biles bilgy bilks bills bimah bimas bimbo binal bindi binds biner bines bings bingy binit binks bints biogs biont biota biped bipod birds birks birle birls biros birrs birse birsy bises bisks bisom biter bites bitos bitou bitsy bitte bitts bivia bivvy bizes bizzo bizzy blabs blads blady blaer blaes blaff blags blahs blain blams blart blase blash blate blats blatt blaud blawn blaws blays blear blebs blech blees blent blert blest blets bleys blimy bling blini blins bliny blips blist blite blits blive blobs blocs blogs blook bloop blore blots blows blowy blubs blude bluds bludy blued blues bluet bluey bluid blume blunk blurs blype boabs boaks boars boart boats bobac bobak bobas bobol bobos bocca bocce bocci boche bocks boded bodes bodge bodhi bodle boeps boets boeuf boffo boffs bogan bogey boggy bogie bogle bogue bogus bohea bohos boils boing boink boite boked bokeh bokes bokos bolar bolas bolds boles bolix bolls bolos bolts bolus bomas bombe bombo bombs bonce bonds boned boner bones bongs bonie bonks bonne bonny bonza bonze booai booay boobs boody booed boofy boogy boohs books booky bools booms boomy boong boons boord boors boose boots boppy borak boral boras borde bords bored boree borel borer bores borgo boric borks borms borna boron borts borty bortz bosie bosks bosky boson bosun botas botel botes bothy botte botts botty bouge bouks boult bouns bourd bourg bourn bouse bousy bouts bovid bowat bowed bower bowes bowet bowie bowls bowne bowrs bowse boxed boxen boxes boxla boxty boyar boyau boyed boyfs boygs boyla boyos boysy bozos braai brach brack bract brads braes brags brail braks braky brame brane brank brans brant brast brats brava bravi braws braxy brays braza braze bream brede breds breem breer brees breid breis breme brens brent brere brers breve brews breys brier bries brigs briki briks brill brims brins brios brise briss brith brits britt brize broch brock brods brogh brogs brome bromo bronc brond brool broos brose brosy brows brugh bruin bruit brule brume brung brusk brust bruts buats buaze bubal bubas bubba bubbe bubby bubus buchu bucko bucks bucku budas budis budos buffa buffe buffi buffo buffs buffy bufos bufty buhls buhrs buiks buist bukes bulbs bulgy bulks bulla bulls bulse bumbo bumfs bumph bumps bumpy bunas bunce bunco bunde bundh bunds bundt bundu bundy bungs bungy bunia bunje bunjy bunko bunks bunns bunts bunty bunya buoys buppy buran buras burbs burds buret burfi burgh burgs burin burka burke burks burls burns buroo burps burqa burro burrs burry bursa burse busby buses busks busky bussu busti busts busty buteo butes butle butoh butts butty butut butyl buzzy bwana bwazi byded bydes byked bykes byres byrls byssi bytes byway caaed cabas caber cabob caboc cabre cacas cacks cacky cadee cades cadge cadgy cadie cadis cadre caeca caese cafes caffs caged cager cages cagot cahow caids cains caird cajon cajun caked cakes cakey calfs calid calif calix calks calla calls calms calmy calos calpa calps calve calyx caman camas cames camis camos campi campo camps campy camus caned caneh caner canes cangs canid canna canns canso canst canto cants canty capas caped capes capex caphs capiz caple capon capos capot capri capul carap carbo carbs carby cardi cards cardy cared carer cares caret carex carks carle carls carns carny carob carom caron carpi carps carrs carse carta carte carts carvy casas casco cased cases casks casky casts casus cates cauda cauks cauld cauls caums caups cauri causa cavas caved cavel caver caves cavie cawed cawks caxon ceaze cebid cecal cecum ceded ceder cedes cedis ceiba ceili ceils celeb cella celli cells celom celts cense cento cents centu ceorl cepes cerci cered ceres cerge ceria ceric cerne ceroc ceros certs certy cesse cesta cesti cetes cetyl cezve chace chack chaco chado chads chaft chais chals chams chana chang chank chape chaps chapt chara chare chark charr chars chary chats chave chavs chawk chaws chaya chays cheep chefs cheka chela chelp chemo chems chere chert cheth chevy chews chewy chiao chias chibs chica chich chico chics chiel chiks chile chimb chimo chimp chine ching chino chins chips chirk chirl chirm chiro chirr chirt chiru chits chive chivs chivy chizz choco chocs chode chogs choil choko choky chola choli cholo chomp chons choof chook choom choon chops chota chott chout choux chowk chows chubs chufa chuff chugs chums churl churr chuse chuts chyle chyme chynd cibol cided cides ciels ciggy cilia cills cimar cimex cinct cines cinqs cions cippi circs cires cirls cirri cisco cissy cists cital cited citer cites cives civet civie civvy clach clade clads claes clags clame clams clans claps clapt claro clart clary clast clats claut clave clavi claws clays cleck cleek cleep clefs clegs cleik clems clepe clept cleve clews clied clies clift clime cline clint clipe clips clipt clits cloam clods cloff clogs cloke clomb clomp clonk clons cloop cloot clops clote clots clour clous clows cloye cloys cloze clubs clues cluey clunk clype cnida coact coady coala coals coaly coapt coarb coate coati coats cobbs cobby cobia coble cobza cocas cocci cocco cocks cocky cocos codas codec coded coden coder codes codex codon coeds coffs cogie cogon cogue cohab cohen cohoe cohog cohos coifs coign coils coins coirs coits coked cokes colas colby colds coled coles coley colic colin colls colly colog colts colza comae comal comas combe combi combo combs comby comer comes comix commo comms commy compo comps compt comte comus coned cones coney confs conga conge congo conia conin conks conky conne conns conte conto conus convo cooch cooed cooee cooer cooey coofs cooks cooky cools cooly coomb cooms coomy coops coopt coost coots cooze copal copay coped copen coper copes coppy copra copsy coqui coram corbe corby cords cored cores corey corgi coria corks corky corms corni corno corns cornu corps corse corso cosec cosed coses coset cosey cosie costa coste costs cotan coted cotes coths cotta cotts coude coups courb courd coure cours couta couth coved coves covin cowal cowan cowed cowks cowls cowps cowry coxae coxal coxed coxes coxib coyau coyed coyer coypu cozed cozen cozes cozey cozie craal crabs crags craic craig crake crame crams crans crape craps crapy crare craws crays creds creel crees crems crena creps crepy crewe crews crias cribs cries crims crine crios cripe crips crise crith crits croci crocs croft crogs cromb crome cronk crons crool croon crops crore crost crout crows croze cruck crudo cruds crudy crues cruet cruft crunk cruor crura cruse crusy cruve crwth cryer ctene cubby cubeb cubed cuber cubes cubit cuddy cuffo cuffs cuifs cuing cuish cuits cukes culch culet culex culls cully culms culpa culti cults culty cumec cundy cunei cunit cunts cupel cupid cuppa cuppy curat curbs curch curds curdy cured curer cures curet curfs curia curie curli curls curns curny currs cursi curst cusec cushy cusks cusps cuspy cusso cusum cutch cuter cutes cutey cutin cutis cutto cutty cutup cuvee cuzes cwtch cyano cyans cycad cycas cyclo cyder cylix cymae cymar cymas cymes cymol cysts cytes cyton czars daals dabba daces dacha dacks dadah dadas dados daffs daffy dagga daggy dagos dahls daiko daine daint daker daled dales dalis dalle dalts daman damar dames damme damns damps dampy dancy dangs danio danks danny dants daraf darbs darcy dared darer dares darga dargs daric daris darks darns darre darts darzi dashi dashy datal dated dater dates datos datto daube daubs dauby dauds dault daurs dauts daven davit dawah dawds dawed dawen dawks dawns dawts dayan daych daynt dazed dazer dazes deads deair deals deans deare dearn dears deary deash deave deaws deawy debag debby debel debes debts debud debur debus debye decad decaf decan decko decks decos dedal deeds deedy deely deems deens deeps deere deers deets deeve deevs defat deffo defis defog degas degum degus deice deids deify deils deism deist deked dekes dekko deled deles delfs delft delis dells delly delos delph delts deman demes demic demit demob demoi demos dempt denar denay dench denes denet denis dents deoxy derat deray dered deres derig derma derms derns derny deros derro derry derth dervs desex deshi desis desks desse devas devel devis devon devos devot dewan dewar dewax dewed dexes dexie dhaba dhaks dhals dhikr dhobi dhole dholl dhols dhoti dhows dhuti diact dials diane diazo dibbs diced dicer dices dicht dicks dicky dicot dicta dicts dicty diddy didie didos didst diebs diels diene diets diffs dight dikas diked diker dikes dikey dildo dilli dills dimbo dimer dimes dimps dinar dined dines dinge dings dinic dinks dinky dinna dinos dints diols diota dippy dipso diram direr dirke dirks dirls dirts disas disci discs dishy disks disme dital ditas dited dites ditsy ditts ditzy divan divas dived dives divis divna divos divot divvy diwan dixie dixit diyas dizen djinn djins doabs doats dobby dobes dobie dobla dobra dobro docht docks docos docus doddy dodos doeks doers doest doeth doffs dogan doges dogey doggo doggy dogie dohyo doilt doily doits dojos dolce dolci doled doles dolia dolls dolma dolor dolos dolts domal domed domes domic donah donas donee doner donga dongs donko donna donne donny donsy doobs dooce doody dooks doole dools dooly dooms doomy doona doorn doors doozy dopas doped doper dopes dorad dorba dorbs doree dores doric doris dorks dorky dorms dormy dorps dorrs dorsa dorse dorts dorty dosai dosas dosed doseh doser doses dosha dotal doted doter dotes dotty douar douce doucs douks doula douma doums doups doura douse douts doved doven dover doves dovie dowar dowds dowed dower dowie dowle dowls dowly downa downs dowps dowse dowts doxed doxes doxie doyen doyly dozed dozer dozes drabs drack draco draff drags drail drams drant draps drats drave draws drays drear dreck dreed dreer drees dregs dreks drent drere drest dreys dribs drice dries drily drips dript droid droil droke drole drome drony droob droog drook drops dropt drouk drows drubs drugs drums drupe druse drusy druxy dryad dryas dsobo dsomo duads duals duans duars dubbo ducal ducat duces ducks ducky ducts duddy duded dudes duels duets duett duffs dufus duing duits dukas duked dukes dukka dulce dules dulia dulls dulse dumas dumbo dumbs dumka dumky dumps dunam dunch dunes dungs dungy dunks dunno dunny dunsh dunts duomi duomo duped duper dupes duple duply duppy dural duras dured dures durgy durns duroc duros duroy durra durrs durry durst durum durzi dusks dusts duxes dwaal dwale dwalm dwams dwang dwaum dweeb dwile dwine dyads dyers dykon dynel dynes dzhos eagre ealed eales eaned eards eared earls earns earnt earst eased easer eases easle easts eathe eaved eaves ebbed ebbet ebons ebook ecads eched eches echos ecrus edema edged edger edges edile edits educe educt eejit eensy eeven eevns effed egads egers egest eggar egged egger egmas ehing eider eidos eigne eiked eikon eilds eisel ejido ekkas elain eland elans elchi eldin elemi elfed eliad elint elmen eloge elogy eloin elops elpee elsin elute elvan elven elver elves emacs embar embay embog embow embox embus emeer emend emerg emery emeus emics emirs emits emmas emmer emmet emmew emmys emoji emong emote emove empts emule emure emyde emyds enarm enate ended ender endew endue enews enfix eniac enlit enmew ennog enoki enols enorm enows enrol ensew ensky entia enure enurn envoi enzym eorls eosin epact epees ephah ephas ephod ephor epics epode epopt epris eques equid erbia erevs ergon ergos ergot erhus erica erick erics ering erned ernes erose erred erses eruct erugo eruvs erven ervil escar escot esile eskar esker esnes esses estoc estop estro etage etape etats etens ethal ethne ethyl etics etnas ettin ettle etuis etwee etyma eughs euked eupad euros eusol evens evert evets evhoe evils evite evohe ewers ewest ewhow ewked exams exeat execs exeem exeme exfil exies exine exing exits exode exome exons expat expos exude exuls exurb eyass eyers eyots eyras eyres eyrie eyrir ezine fabby faced facer faces facia facta facts faddy faded fader fades fadge fados faena faery faffs faffy fagin faiks fails faine fains fairs faked faker fakes fakey fakie fakir falaj falls famed fames fanal fands fanes fanga fango fangs fanks fanon fanos fanum faqir farad farci farcy fards fared farer fares farle farls farms faros farro farse farts fasci fasti fasts fated fates fatly fatso fatwa faugh fauld fauns faurd fauts fauve favas favel faver faves favus fawns fawny faxed faxes fayed fayer fayne fayre fazed fazes feals feare fears feart fease feats feaze feces fecht fecit fecks fedex feebs feeds feels feens feers feese feeze fehme feint feist felch felid fells felly felts felty femal femes femmy fends fendy fenis fenks fenny fents feods feoff ferer feres feria ferly fermi ferms ferns ferny fesse festa fests festy fetas feted fetes fetor fetta fetts fetwa feuar feuds feued feyed feyer feyly fezes fezzy fiars fiats fibro fices fiche fichu ficin ficos fides fidge fidos fiefs fient fiere fiers fiest fifed fifer fifes fifis figgy figos fiked fikes filar filch filed files filii filks fille fillo fills filmi films filos filum finca finds fined fines finis finks finny finos fiord fiqhs fique fired firer fires firie firks firms firns firry firth fiscs fisks fists fisty fitch fitly fitna fitte fitts fiver fives fixed fixes fixit fjeld flabs flaff flags flaks flamm flams flamy flane flans flaps flary flats flava flawn flaws flawy flaxy flays fleam fleas fleek fleer flees flegs fleme fleur flews flexi flexo fleys flics flied flies flimp flims flips flirs flisk flite flits flitt flobs flocs floes flogs flong flops flors flory flosh flota flote flows flubs flued flues fluey fluky flump fluor flurr fluty fluyt flyby flype flyte foals foams foehn fogey fogie fogle fogou fohns foids foils foins folds foley folia folic folie folks folky fomes fonda fonds fondu fones fonly fonts foods foody fools foots footy foram forbs forby fordo fords forel fores forex forks forky forme forms forts forza forze fossa fosse fouat fouds fouer fouet foule fouls fount fours fouth fovea fowls fowth foxed foxes foxie foyle foyne frabs frack fract frags fraim franc frape fraps frass frate frati frats fraus frays frees freet freit fremd frena freon frere frets fribs frier fries frigs frise frist frith frits fritt frize frizz froes frogs frons frore frorn frory frosh frows frowy frugs frump frush frust fryer fubar fubby fubsy fucks fucus fuddy fudgy fuels fuero fuffs fuffy fugal fuggy fugie fugio fugle fugly fugus fujis fulls fumed fumer fumes fumet fundi funds fundy fungo fungs funks fural furan furca furls furol furrs furth furze furzy fused fusee fusel fuses fusil fusks fusts fusty futon fuzed fuzee fuzes fuzil fyces fyked fykes fyles fyrds fytte gabba gabby gable gaddi gades gadge gadid gadis gadje gadjo gadso gaffs gaged gager gages gaids gains gairs gaita gaits gaitt gajos galah galas galax galea galed gales galls gally galop galut galvo gamas gamay gamba gambe gambo gambs gamed games gamey gamic gamin gamme gammy gamps ganch gandy ganef ganev gangs ganja ganof gants gaols gaped gaper gapes gapos gappy garbe garbo garbs garda gares garis garms garni garre garth garum gases gasps gaspy gasts gatch gated gater gates gaths gator gauch gaucy gauds gauje gault gaums gaumy gaups gaurs gauss gauzy gavot gawcy gawds gawks gawps gawsy gayal gazal gazar gazed gazes gazon gazoo geals geans geare gears geats gebur gecks geeks geeps geest geist geits gelds gelee gelid gelly gelts gemel gemma gemmy gemot genal genas genes genet genic genii genip genny genoa genom genro gents genty genua genus geode geoid gerah gerbe geres gerle germs germy gerne gesse gesso geste gests getas getup geums geyan geyer ghast ghats ghaut ghazi ghees ghest ghyll gibed gibel giber gibes gibli gibus gifts gigas gighe gigot gigue gilas gilds gilet gills gilly gilpy gilts gimel gimme gimps gimpy ginch ginge gings ginks ginny ginzo gipon gippo gippy girds girls girns giron giros girrs girsh girts gismo gisms gists gitch gites giust gived gives gizmo glace glads glady glaik glair glams glans glary glaum glaur glazy gleba glebe gleby glede gleds gleed gleek glees gleet gleis glens glent gleys glial glias glibs gliff glift glike glime glims glisk glits glitz gloam globi globs globy glode glogg gloms gloop glops glost glout glows gloze glued gluer glues gluey glugs glume glums gluon glute gluts gnarl gnarr gnars gnats gnawn gnaws gnows goads goafs goals goary goats goaty goban gobar gobbi gobbo gobby gobis gobos godet godso goels goers goest goeth goety gofer goffs gogga gogos goier gojis golds goldy goles golfs golpe golps gombo gomer gompa gonch gonef gongs gonia gonif gonks gonna gonof gonys gonzo gooby goods goofs googs gooky goold gools gooly goons goony goops goopy goors goory goosy gopak gopik goral goras gored gores goris gorms gormy gorps gorse gorsy gosht gosse gotch goths gothy gotta gouch gouks goura gouts gouty gowan gowds gowfs gowks gowls gowns goxes goyim goyle graal grabs grads graff graip grama grame gramp grams grana grans grapy gravs grays grebe grebo grece greek grees grege grego grein grens grese greve grews greys grice gride grids griff grift grigs grike grins griot grips gript gripy grise grist grisy grith grits grize groat grody grogs groks groma grone groof grosz grots grouf grovy grows grrls grrrl grubs grued grues grufe grume grump grund gryce gryde gryke grype grypt guaco guana guano guans guars gucks gucky gudes guffs gugas guids guimp guiro gulag gular gulas gules gulet gulfs gulfy gulls gulph gulps gulpy gumma gummi gumps gundy gunge gungy gunks gunky gunny guqin gurdy gurge gurls gurly gurns gurry gursh gurus gushy gusla gusle gusli gussy gusts gutsy gutta gutty guyed guyle guyot guyse gwine gyals gyans gybed gybes gyeld gymps gynae gynie gynny gynos gyoza gypos gyppo gyppy gyral gyred gyres gyron gyros gyrus gytes gyved gyves haafs haars hable habus hacek hacks hadal haded hades hadji hadst haems haets haffs hafiz hafts haggs hahas haick haika haiks haiku hails haily hains haint hairs haith hajes hajis hajji hakam hakas hakea hakes hakim hakus halal haled haler hales halfa halfs halid hallo halls halma halms halon halos halse halts halva halwa hamal hamba hamed hames hammy hamza hanap hance hanch hands hangi hangs hanks hanky hansa hanse hants haole haoma hapax haply happi hapus haram hards hared hares harim harks harls harms harns haros harps harts hashy hasks hasps hasta hated hates hatha hauds haufs haugh hauld haulm hauls hault hauns hause haver haves hawed hawks hawms hawse hayed hayer hayey hayle hazan hazed hazer hazes heads heald heals heame heaps heapy heare hears heast heats heben hebes hecht hecks heder hedgy heeds heedy heels heeze hefte hefts heids heigh heils heirs hejab hejra heled heles helio hells helms helos helot helps helve hemal hemes hemic hemin hemps hempy hench hends henge henna henny henry hents hepar herbs herby herds heres herls herma herms herns heros herry herse hertz herye hesps hests hetes heths heuch heugh hevea hewed hewer hewgh hexad hexed hexer hexes hexyl heyed hiant hicks hided hider hides hiems highs hight hijab hijra hiked hiker hikes hikoi hilar hilch hillo hills hilts hilum hilus himbo hinau hinds hings hinky hinny hints hiois hiply hired hiree hirer hires hissy hists hithe hived hiver hives hizen hoaed hoagy hoars hoary hoast hobos hocks hocus hodad hodja hoers hogan hogen hoggs hoghs hohed hoick hoied hoiks hoing hoise hokas hoked hokes hokey hokis hokku hokum holds holed holes holey holks holla hollo holme holms holon holos holts homas homed homes homey homie homme honan honda honds honed honer hones hongi hongs honks honky hooch hoods hoody hooey hoofs hooka hooks hooky hooly hoons hoops hoord hoors hoosh hoots hooty hoove hopak hoped hoper hopes hoppy horah horal horas horis horks horme horns horst horsy hosed hosel hosen hoser hoses hosey hosta hosts hotch hoten hotty houff houfs hough houri hours houts hovea hoved hoven hoves howbe howes howff howfs howks howls howre howso hoxed hoxes hoyas hoyed hoyle hubby hucks hudna hudud huers huffs huffy huger huggy huhus huias hulas hules hulks hulky hullo hulls hully humas humfs humic humps humpy hunks hunts hurds hurls hurly hurra hurst hurts hushy husks husos hutia huzza huzzy hwyls hydra hyens hygge hying hykes hylas hyleg hyles hylic hymns hynde hyoid hyped hypes hypha hyphy hypos hyrax hyson hythe iambi iambs ibrik icers iched iches ichor icier icker ickle icons ictal ictic ictus idant ideas idees ident idled idles idola idols idyls iftar igapo igged iglus ihram ikans ikats ikons ileac ileal ileum ileus iliad ilial ilium iller illth imago imams imari imaum imbar imbed imide imido imids imine imino immew immit immix imped impis impot impro imshi imshy inapt inarm inbye incel incle incog incus incut indew india indie indol indow indri indue inerm infix infos infra ingan ingle inion inked inker inkle inned innit inorb inrun inset inspo intel intil intis intra inula inure inurn inust invar inwit iodic iodid iodin iotas ippon irade irids iring irked iroko irone irons isbas ishes isled isles isnae issei istle items ither ivied ivies ixias ixnay ixora ixtle izard izars izzat jaaps jabot jacal jacks jacky jaded jades jafas jaffa jagas jager jaggs jaggy jagir jagra jails jaker jakes jakey jalap jalop jambe jambo jambs jambu james jammy jamon janes janns janny janty japan japed japer japes jarks jarls jarps jarta jarul jasey jaspe jasps jatos jauks jaups javas javel jawan jawed jaxie jeans jeats jebel jedis jeels jeely jeeps jeers jeeze jefes jeffs jehad jehus jelab jello jells jembe jemmy jenny jeons jerid jerks jerry jesse jests jesus jetes jeton jeune jewed jewie jhala jiaos jibba jibbs jibed jiber jibes jiffs jiggy jigot jihad jills jilts jimmy jimpy jingo jinks jinne jinni jinns jirds jirga jirre jisms jived jiver jives jivey jnana jobed jobes jocko jocks jocky jocos jodel joeys johns joins joked jokes jokey jokol joled joles jolls jolts jolty jomon jomos jones jongs jonty jooks joram jorum jotas jotty jotun joual jougs jouks joule jours jowar jowed jowls jowly joyed jubas jubes jucos judas judgy judos jugal jugum jujus juked jukes jukus julep jumar jumby jumps junco junks junky jupes jupon jural jurat jurel jures justs jutes jutty juves juvie kaama kabab kabar kabob kacha kacks kadai kades kadis kafir kagos kagus kahal kaiak kaids kaies kaifs kaika kaiks kails kaims kaing kains kakas kakis kalam kales kalif kalis kalpa kamas kames kamik kamis kamme kanae kanas kandy kaneh kanes kanga kangs kanji kants kanzu kaons kapas kaphs kapok kapow kapus kaput karas karat karks karns karoo karos karri karst karsy karts karzy kasha kasme katal katas katis katti kaugh kauri kauru kaury kaval kavas kawas kawau kawed kayle kayos kazis kazoo kbars kebar kebob kecks kedge kedgy keech keefs keeks keels keema keeno keens keeps keets keeve kefir kehua keirs kelep kelim kells kelly kelps kelpy kelts kelty kembo kembs kemps kempt kempy kenaf kench kendo kenos kente kents kepis kerbs kerel kerfs kerky kerma kerne kerns keros kerry kerve kesar kests ketas ketch ketes ketol kevel kevil kexes keyed keyer khadi khafs khans khaph khats khaya khazi kheda kheth khets khoja khors khoum khuds kiaat kiack kiang kibbe kibbi kibei kibes kibla kicks kicky kiddo kiddy kidel kidge kiefs kiers kieve kievs kight kikoi kiley kilim kills kilns kilos kilps kilts kilty kimbo kinas kinda kinds kindy kines kings kinin kinks kinos kiore kipes kippa kipps kirby kirks kirns kirri kisan kissy kists kited kiter kites kithe kiths kitul kivas kiwis klang klaps klett klick klieg kliks klong kloof kluge klutz knags knaps knarl knars knaur knawe knees knell knish knits knive knobs knops knosp knots knout knowe knows knubs knurl knurr knurs knuts koans koaps koban kobos koels koffs kofta kogal kohas kohen kohls koine kojis kokam kokas koker kokra kokum kolas kolos kombu konbu kondo konks kooks kooky koori kopek kophs kopje koppa korai koras korat kores korma koros korun korus koses kotch kotos kotow koura kraal krabs kraft krais krait krang krans kranz kraut krays kreep kreng krewe krona krone kroon krubi krunk ksars kubie kudos kudus kudzu kufis kugel kuias kukri kukus kulak kulan kulas kulfi kumis kumys kuris kurre kurta kurus kusso kutas kutch kutis kutus kuzus kvass kvell kwela kyack kyaks kyang kyars kyats kybos kydst kyles kylie kylin kylix kyloe kynde kynds kypes kyrie kytes kythe laari labda labia labis labra laced lacer laces lacet lacey lacks laddy laded lader lades laers laevo lagan lahal lahar laich laics laids laigh laika laiks laird lairs lairy laith laity laked laker lakes lakhs lakin laksa laldy lalls lamas lambs lamby lamed lamer lames lamia lammy lamps lanai lanas lanch lande lands lanes lanks lants lapin lapis lapje larch lards lardy laree lares largo laris larks larky larns larnt larum lased laser lases lassi lassu lassy lasts latah lated laten latex lathi laths lathy latke latus lauan lauch lauds laufs laund laura laval lavas laved laver laves lavra lavvy lawed lawer lawin lawks lawns lawny laxed laxer laxes laxly layed layin layup lazar lazed lazes lazos lazzi lazzo leads leady leafs leaks leams leans leany leaps leare lears leary leats leavy leaze leben leccy ledes ledgy ledum leear leeks leeps leers leese leets leeze lefte lefts leger leges legge leggo legit lehrs lehua leirs leish leman lemed lemel lemes lemma lemme lends lenes lengs lenis lenos lense lenti lento leone lepid lepra lepta lered leres lerps leses lests letch lethe letup leuch leuco leuds leugh levas levee leves levin levis lewis lexes lexis lezes lezza lezzy liana liane liang liard liars liart liber libra libri lichi licht licit licks lidar lidos liefs liens liers lieus lieve lifer lifes lifts ligan liger ligge ligne liked liker likes likin lills lilos lilts liman limas limax limba limbi limbs limby limed limen limes limey limma limns limos limpa limps linac linch linds lindy lined lines liney linga lings lingy linin links linky linns linny linos lints linty linum linux lions lipas lipes lipin lipos lippy liras lirks lirot lisks lisle lisps lists litai litas lited liter lites litho liths litre lived liven lives livor livre llano loach loads loafs loams loans loast loave lobar lobed lobes lobos lobus loche lochs locie locis locks locos locum loden lodes loess lofts logan loges loggy logia logie logoi logon logos lohan loids loins loipe loirs lokes lolls lolly lolog lomas lomed lomes loner longa longe longs looby looed looey loofa loofs looie looks looky looms loons loony loops loord loots loped loper lopes loppy loral loran lords lordy lorel lores loric loris losed losel losen loses lossy lotah lotas lotes lotic lotos lotsa lotta lotte lotto lotus loued lough louie louis louma lound louns loupe loups loure lours loury louts lovat loved loves lovey lovie lowan lowed lowes lownd lowne lowns lowps lowry lowse lowts loxed loxes lozen luach luaus lubed lubes lubra luces lucks lucre ludes ludic ludos luffa luffs luged luger luges lulls lulus lumas lumbi lumme lummy lumps lunas lunes lunet lungi lungs lunks lunts lupin lured lurer lures lurex lurgi lurgy lurks lurry lurve luser lushy lusks lusts lusus lutea luted luter lutes luvvy luxed luxer luxes lweis lyams lyard lyart lyase lycea lycee lycra lymes lynes lyres lysed lyses lysin lysis lysol lyssa lyted lytes lythe lytic lytta maaed maare maars mabes macas maced macer maces mache machi machs macks macle macon madge madid madre maerl mafic mages maggs magot magus mahoe mahua mahwa maids maiko maiks maile maill mails maims mains maire mairs maise maist makar makes makis makos malam malar malas malax males malic malik malis malls malms malmy malts malty malus malva malwa mamas mamba mamee mamey mamie manas manat mandi maneb maned maneh manes manet mangs manis manky manna manos manse manta manto manty manul manus mapau maqui marae marah maras marcs mardy mares marge margs maria marid marka marks marle marls marly marms maron maror marra marri marse marts marvy masas mased maser mases mashy masks massa massy masts masty masus matai mated mater mates maths matin matlo matte matts matza matzo mauby mauds mauls maund mauri mausy mauts mauzy maven mavie mavin mavis mawed mawks mawky mawns mawrs maxed maxes maxis mayan mayas mayed mayos mayst mazed mazer mazes mazey mazut mbira meads meals meane means meany meare mease meath meats mebos mechs mecks medii medle meeds meers meets meffs meins meint meiny meith mekka melas melba melds melic melik mells melts melty memes memos menad mends mened menes menge mengs mensa mense mensh menta mento menus meous meows merch mercs merde mered merel merer meres meril meris merks merle merls merse mesal mesas mesel meses meshy mesic mesne meson messy mesto meted metes metho meths metic metif metis metol metre meuse meved meves mewed mewls meynt mezes mezze mezzo mhorr miaou miaow miasm miaul micas miche micht micks micky micos micra middy midgy midis miens mieve miffs miffy mifty miggs mihas mihis miked mikes mikra mikva milch milds miler miles milfs milia milko milks mille mills milor milos milpa milts milty miltz mimed mimeo mimer mimes mimsy minae minar minas mincy minds mined mines minge mings mingy minis minke minks minny minos mints mired mires mirex mirid mirin mirks mirky mirly miros mirvs mirza misch misdo mises misgo misos missa mists misty mitch miter mites mitis mitre mitts mixed mixen mixer mixes mixte mixup mizen mizzy mneme moans moats mobby mobes mobey mobie moble mochi mochs mochy mocks moder modes modge modii modus moers mofos moggy mohel mohos mohrs mohua mohur moile moils moira moire moits mojos mokes mokis mokos molal molas molds moled moles molla molls molly molto molts molys momes momma mommy momus monad monal monas monde mondo moner mongo mongs monic monie monks monos monte monty moobs mooch moods mooed mooks moola mooli mools mooly moong moons moony moops moors moory moots moove moped moper mopes mopey moppy mopsy mopus morae moras morat moray morel mores moria morne morns morra morro morse morts mosed moses mosey mosks mosso moste mosts moted moten motes motet motey moths mothy motis motte motts motty motus motza mouch moues mould mouls moups moust mousy moved moves mowas mowed mowra moxas moxie moyas moyle moyls mozed mozes mozos mpret mucho mucic mucid mucin mucks mucor mucro mudge mudir mudra muffs mufti mugga muggs muggy muhly muids muils muirs muist mujik mulct muled mules muley mulga mulie mulla mulls mulse mulsh mumms mumps mumsy mumus munga munge mungo mungs munis munts muntu muons muras mured mures murex murid murks murls murly murra murre murri murrs murry murti murva musar musca mused muser muses muset musha musit musks musos musse mussy musth musts mutch muted muter mutes mutha mutis muton mutts muxed muxes muzak muzzy mvule myall mylar mynah mynas myoid myoma myope myops myopy mysid mythi myths mythy myxos mzees naams naans nabes nabis nabks nabla nabob nache nacho nacre nadas naeve naevi naffs nagas naggy nagor nahal naiad naifs naiks nails naira nairu naked naker nakfa nalas naled nalla named namer names namma namus nanas nance nancy nandu nanna nanos nanua napas naped napes napoo nappa nappe nappy naras narco narcs nards nares naric naris narks narky narre nashi natch nates natis natty nauch naunt navar naves navew navvy nawab nazes nazir nazis nduja neafe neals neaps nears neath neats nebek nebel necks neddy needs neeld neele neemb neems neeps neese neeze negro negus neifs neist neive nelis nelly nemas nemns nempt nenes neons neper nepit neral nerds nerka nerks nerol nerts nertz nervy nests netes netop netts netty neuks neume neums nevel neves nevus newbs newed newel newie newsy newts nexts nexus ngaio ngana ngati ngoma ngwee nicad nicht nicks nicol nidal nided nides nidor nidus niefs nieve nifes niffs niffy nifty niger nighs nihil nikab nikah nikau nills nimbi nimbs nimps niner nines ninon nipas nippy niqab nirls nirly nisei nisse nisus niter nites nitid niton nitre nitro nitry nitty nival nixed nixer nixes nixie nizam nkosi noahs nobby nocks nodal noddy nodes nodus noels noggs nohow noils noily noint noirs noles nolls nolos nomas nomen nomes nomic nomoi nomos nonas nonce nones nonet nongs nonis nonny nonyl noobs nooit nooks nooky noons noops nopal noria noris norks norma norms nosed noser noses notal noted noter notes notum nould noule nouls nouns nouny noups novae novas novum noway nowed nowls nowts nowty noxal noxes noyau noyed noyes nubby nubia nucha nuddy nuder nudes nudie nudzh nuffs nugae nuked nukes nulla nulls numbs numen nummy nunny nurds nurdy nurls nurrs nutso nutsy nyaff nyala nying nyssa oaked oaker oakum oared oases oasis oasts oaten oater oaths oaves obang obeah obeli obeys obias obied obiit obits objet oboes obole oboli obols occam ocher oches ochre ochry ocker ocrea octad octan octas octyl oculi odahs odals odeon odeum odism odist odium odors odour odyle odyls ofays offed offie oflag ofter ogams ogeed ogees oggin ogham ogive ogled ogler ogles ogmic ogres ohias ohing ohmic ohone oidia oiled oiler oinks oints ojime okapi okays okehs okras oktas oldie oleic olein olent oleos oleum olios ollas ollav oller ollie ology olpae olpes omasa omber ombus omens omers omits omlah omovs omrah oncer onces oncet oncus onely oners onery onium onkus onlay onned ontic oobit oohed oomph oonts ooped oorie ooses ootid oozed oozes opahs opals opens opepe oping oppos opsin opted opter orach oracy orals orang orant orate orbed orcas orcin ordos oread orfes orgia orgic orgue oribi oriel orixa orles orlon orlop ormer ornis orpin orris ortho orval orzos oscar oshac osier osmic osmol ossia ostia otaku otary ottar ottos oubit oucht ouens ouija oulks oumas oundy oupas ouped ouphe ouphs ourie ousel ousts outby outed outre outro outta ouzel ouzos ovals ovels ovens overs ovist ovoli ovolo ovule owche owies owled owler owlet owned owres owrie owsen oxbow oxers oxeye oxids oxies oxime oxims oxlip oxter oyers ozeki ozzie paals paans pacas paced pacer paces pacey pacha packs pacos pacta pacts padis padle padma padre padri paean paedo paeon paged pager pages pagle pagod pagri paiks pails pains paire pairs paisa paise pakka palas palay palea paled pales palet palis palki palla palls pally palms palmy palpi palps palsa pampa panax pance panda pands pandy paned panes panga pangs panim panko panne panni panto pants panty paoli paolo papas papaw papes pappi pappy parae paras parch pardi pards pardy pared paren pareo pares pareu parev parge pargo paris parki parks parky parle parly parma parol parps parra parrs parti parts parve parvo paseo pases pasha pashm paska paspy passe pasts pated paten pater pates paths patin patka patly patte patus pauas pauls pavan paved paven paver paves pavid pavin pavis pawas pawaw pawed pawer pawks pawky pawls pawns paxes payed payor paysd peage peags peaks peaky peals peans peare pears peart pease peats peaty peavy peaze pebas pechs pecke pecks pecky pedes pedis pedro peece peeks peels peens peeoy peepe peeps peers peery peeve peggy peghs peins peise peize pekan pekes pekin pekoe pelas pelau peles pelfs pells pelma pelon pelta pelts pends pendu pened penes pengo penie penis penks penna penni pents peons peony pepla pepos peppy pepsi perai perce percs perdu perdy perea peres peris perks perms perns perog perps perry perse perst perts perve pervo pervs pervy pesos pests pesty petar peter petit petre petri petti petto pewee pewit peyse phage phang phare pharm pheer phene pheon phese phial phish phizz phlox phoca phono phons phots phpht phuts phyla phyle piani pians pibal pical picas piccy picks picot picra picul piend piers piert pieta piets piezo pight pigmy piing pikas pikau piked piker pikes pikey pikis pikul pilae pilaf pilao pilar pilau pilaw pilch pilea piled pilei piler piles pilis pills pilow pilum pilus pimas pimps pinas pined pines pingo pings pinko pinks pinna pinny pinon pinot pinta pints pinup pions piony pious pioye pioys pipal pipas piped pipes pipet pipis pipit pippy pipul pirai pirls pirns pirog pisco pises pisky pisos pissy piste pitas piths piton pitot pitta piums pixes pized pizes plaas plack plage plans plaps plash plasm plast plats platt platy playa plays pleas plebe plebs plena pleon plesh plews plica plies plims pling plink ploat plods plong plonk plook plops plots plotz plouk plows ploye ploys plues pluff plugs plums plumy pluot pluto plyer poach poaka poake poboy pocks pocky podal poddy podex podge podgy podia poems poeps poets pogey pogge pogos pohed poilu poind pokal poked pokes pokey pokie poled poler poles poley polio polis polje polks polls polly polos polts polys pombe pomes pommy pomos pomps ponce poncy ponds pones poney ponga pongo pongs pongy ponks ponts ponty ponzu poods pooed poofs poofy poohs pooja pooka pooks pools poons poops poopy poori poort poots poove poovy popes poppa popsy porae poral pored porer pores porge porgy porin porks porky porno porns porny porta ports porty posed poses posey posho posts potae potch poted potes potin potoo potsy potto potts potty pouff poufs pouke pouks poule poulp poult poupe poupt pours pouts powan powin pownd powns powny powre poxed poxes poynt poyou poyse pozzy praam prads prahu prams prana prang praos prase prate prats pratt praty praus prays predy preed prees preif prems premy prent preon preop preps presa prese prest preve prexy preys prial pricy prief prier pries prigs prill prima primi primp prims primy prink prion prise priss proas probs prods proem profs progs proin proke prole proll promo proms pronk props prore proso pross prost prosy proto proul prows proyn prunt pruta pryer pryse pseud pshaw psion psoae psoai psoas psora psych psyop pubco pubes pubis pucan pucer puces pucka pucks puddy pudge pudic pudor pudsy pudus puers puffa puffs puggy pugil puhas pujah pujas pukas puked puker pukes pukey pukka pukus pulao pulas puled puler pules pulik pulis pulka pulks pulli pulls pully pulmo pulps pulus pumas pumie pumps punas punce punga pungs punji punka punks punky punny punto punts punty pupae pupas pupus purda pured pures purin puris purls purpy purrs pursy purty puses pusle putid puton putti putto putts puzel pwned pyats pyets pygal pyins pylon pyned pynes pyoid pyots pyral pyran pyres pyrex pyric pyros pyxed pyxes pyxie pyxis pzazz qadis qaids qajaq qanat qapik qibla qophs qorma quads quaff quags quair quais quaky quale quant quare quass quate quats quayd quays qubit quean queme quena quern queyn queys quich quids quiff quims quina quine quino quins quint quipo quips quipu quire quirt quist quits quoad quods quoif quoin quoit quoll quonk quops qursh quyte rabat rabic rabis raced races rache racks racon radge radix radon raffs rafts ragas ragde raged ragee rager rages ragga raggs raggy ragis ragus rahed rahui raias raids raiks raile rails raine rains raird raita raits rajas rajes raked rakee raker rakes rakia rakis rakus rales ramal ramee ramet ramie ramin ramis rammy ramps ramus ranas rance rands ranee ranga rangi rangs rangy ranid ranis ranke ranks rants raped raper rapes raphe rappe rared raree rares rarks rased raser rases rasps rasse rasta ratal ratan ratas ratch rated ratel rater rates ratha rathe raths ratoo ratos ratus rauns raupo raved ravel raver raves ravey ravin rawer rawin rawly rawns raxed raxes rayah rayas rayed rayle rayne razed razee razer razes razoo readd reads reais reaks realo reals reame reams reamy reans reaps rears reast reata reate reave rebbe rebec rebid rebit rebop rebuy recal recce recco reccy recit recks recon recta recti recto redan redds reddy reded redes redia redid redip redly redon redos redox redry redub redux redye reech reede reeds reefs reefy reeks reeky reels reens reest reeve refed refel reffo refis refix refly refry regar reges reggo regie regma regna regos regur rehem reifs reify reiki reiks reink reins reird reist reive rejig rejon reked rekes rekey relet relie relit rello reman remap remen remet remex remix renay rends reney renga renig renin renne renos rente rents reoil reorg repeg repin repla repos repot repps repro reran rerig resat resaw resay resee reses resew resid resit resod resow resto rests resty resus retag retax retem retia retie retox revet revie rewan rewax rewed rewet rewin rewon rewth rexes rezes rheas rheme rheum rhies rhime rhine rhody rhomb rhone rhumb rhyne rhyta riads rials riant riata ribas ribby ribes riced ricer rices ricey richt ricin ricks rides ridgy ridic riels riems rieve rifer riffs rifte rifts rifty riggs rigol riled riles riley rille rills rimae rimed rimer rimes rimus rinds rindy rines rings rinks rioja riots riped ripes ripps rises rishi risks risps risus rites ritts ritzy rivas rived rivel riven rives riyal rizas roads roams roans roars roary roate robed robes roble rocks roded rodes roguy rohes roids roils roily roins roist rojak rojis roked roker rokes rolag roles rolfs rolls romal roman romeo romps ronde rondo roneo rones ronin ronne ronte ronts roods roofs roofy rooks rooky rooms roons roops roopy roosa roose roots rooty roped roper ropes ropey roque roral rores roric rorid rorie rorts rorty rosed roses roset roshi rosin rosit rosti rosts rotal rotan rotas rotch roted rotes rotis rotls roton rotos rotte rouen roues roule rouls roums roups roupy roust routh routs roved roven roves rowan rowed rowel rowen rowie rowme rownd rowth rowts royne royst rozet rozit ruana rubai rubby rubel rubes rubin ruble rubli rubus ruche rucks rudas rudds rudes rudie rudis rueda ruers ruffe ruffs rugae rugal ruggy ruing ruins rukhs ruled rules rumal rumbo rumen rumes rumly rummy rumpo rumps rumpy runch runds runed runes rungs runic runny runts runty rupia rurps rurus rusas ruses rushy rusks rusma russe rusts ruths rutin rutty ryals rybat ryked rykes rymme rynds ryots ryper saags sabal sabed saber sabes sabha sabin sabir sable sabot sabra sabre sacks sacra saddo sades sadhe sadhu sadis sados sadza safed safes sagas sager sages saggy sagos sagum saheb sahib saice saick saics saids saiga sails saims saine sains sairs saist saith sajou sakai saker sakes sakia sakis sakti salal salat salep sales salet salic salix salle salmi salol salop salpa salps salse salto salts salue salut saman samas samba sambo samek samel samen sames samey samfu sammy sampi samps sands saned sanes sanga sangh sango sangs sanko sansa santo sants saola sapan sapid sapor saran sards sared saree sarge sargo sarin saris sarks sarky sarod saros sarus saser sasin sasse satai satay sated satem sates satis sauba sauch saugh sauls sault saunt saury sauts saved saver saves savey savin sawah sawed sawer saxes sayed sayer sayid sayne sayon sayst sazes scabs scads scaff scags scail scala scall scams scand scans scapa scape scapi scarp scars scart scath scats scatt scaud scaup scaur scaws sceat scena scend schav schmo schul schwa sclim scody scogs scoog scoot scopa scops scots scoug scoup scowp scows scrab scrae scrag scran scrat scraw scray scrim scrip scrob scrod scrog scrow scudi scudo scuds scuff scuft scugs sculk scull sculp sculs scums scups scurf scurs scuse scuta scute scuts scuzz scyes sdayn sdein seals seame seams seamy seans seare sears sease seats seaze sebum secco sechs sects seder sedes sedge sedgy sedum seeds seeks seeld seels seely seems seeps seepy seers sefer segar segni segno segol segos sehri seifs seils seine seirs seise seism seity seiza sekos sekts selah seles selfs sella selle sells selva semee semes semie semis senas sends senes sengi senna senor sensa sensi sente senti sents senvy senza sepad sepal sepic sepoy septa septs serac serai seral sered serer seres serfs serge seric serin serks seron serow serra serre serrs serry servo sesey sessa setae setal seton setts sewan sewar sewed sewel sewen sewin sexed sexer sexes sexto sexts seyen shads shags shahs shako shakt shalm shaly shama shams shand shans shaps sharn shash shaul shawm shawn shaws shaya shays shchi sheaf sheal sheas sheds sheel shend shent sheol sherd shere shero shets sheva shewn shews shiai shiel shier shies shill shily shims shins ships shirr shirs shish shiso shist shite shits shiur shiva shive shivs shlep shlub shmek shmoe shoat shoed shoer shoes shogi shogs shoji shojo shola shool shoon shoos shope shops shorl shote shots shott showd shows shoyu shred shris shrow shtik shtum shtup shule shuln shuls shuns shura shute shuts shwas shyer sials sibbs sibyl sices sicht sicko sicks sicky sidas sided sider sides sidha sidhe sidle sield siens sient sieth sieur sifts sighs sigil sigla signa signs sijos sikas siker sikes silds siled silen siler siles silex silks sills silos silts silty silva simar simas simba simis simps simul sinds sined sines sings sinhs sinks sinky sinus siped sipes sippy sired siree sires sirih siris siroc sirra sirup sisal sises sista sists sitar sited sites sithe sitka situp situs siver sixer sixes sixmo sixte sizar sized sizel sizer sizes skags skail skald skank skart skats skatt skaws skean skear skeds skeed skeef skeen skeer skees skeet skegg skegs skein skelf skell skelm skelp skene skens skeos skeps skers skets skews skids skied skies skiey skimo skims skink skins skint skios skips skirl skirr skite skits skive skivy sklim skoal skody skoff skogs skols skool skort skosh skran skrik skuas skugs skyed skyer skyey skyfs skyre skyrs skyte slabs slade slaes slags slaid slake slams slane slank slaps slart slats slaty slaws slays slebs sleds sleer slews sleys slier slily slims slipe slips slipt slish slits slive sloan slobs sloes slogs sloid slojd slomo sloom sloot slops slopy slorm slots slove slows sloyd slubb slubs slued slues sluff slugs sluit slums slurb slurs sluse slyer slype smaak smaik smalm smalt smarm smaze smeek smees smeik smeke smerk smews smirr smirs smits smogs smoko smolt smoor smoot smore smorg smout smowt smugs smurs smush smuts snabs snafu snags snaps snarf snark snars snary snash snath snaws snead sneap snebs sneck sneds sneed snees snell snibs snick snies snift snigs snips snipy snirt snits snobs snods snoek snoep snogs snoke snood snook snool snoot snots snowk snows snubs snugs snush snyes soaks soaps soare soars soave sobas socas soces socko socks socle sodas soddy sodic sodom sofar sofas softa softs softy soger sohur soils soily sojas sojus sokah soken sokes sokol solah solan solas solde soldi soldo solds soled solei soler soles solon solos solum solus soman somas sonce sonde sones songs sonly sonne sonny sonse sonsy sooey sooks sooky soole sools sooms soops soote soots sophs sophy sopor soppy sopra soral soras sorbo sorbs sorda sordo sords sored soree sorel sorer sores sorex sorgo sorns sorra sorta sorts sorus soths sotol souce souct sough souks souls soums soups soupy sours souse souts sowar sowce sowed sowff sowfs sowle sowls sowms sownd sowne sowps sowse sowth soyas soyle soyuz sozin spacy spado spaed spaer spaes spags spahi spail spain spait spake spald spale spall spalt spams spane spang spans spard spars spart spate spats spaul spawl spaws spayd spays spaza spazz speal spean speat specs spect speel speer speil speir speks speld spelk speos spets speug spews spewy spial spica spide spier spies spiff spifs spile spims spina spink spins spirt spiry spits spitz spivs splay splog spode spods spoom spoor spoot spork sposh spots sprad sprag sprat spred sprew sprit sprod sprog sprue sprug spuds spued spuer spues spugs spule spume spumy spurs sputa spyal spyre squab squaw squeg squid squit squiz stabs stade stags stagy staig stane stang staph staps starn starr stars stats staun staws stays stean stear stedd stede steds steek steem steen steil stela stele stell steme stems stend steno stens stent steps stept stere stets stews stewy steys stich stied sties stilb stile stime stims stimy stipa stipe stire stirk stirp stirs stive stivy stoae stoai stoas stoat stobs stoep stogy stoit stoln stoma stond stong stonk stonn stook stoor stope stops stopt stoss stots stott stoun stoup stour stown stowp stows strad strae strag strak strep strew stria strig strim strop strow stroy strum stubs stude studs stull stulm stumm stums stuns stupa stupe sture sturt styed styes styli stylo styme stymy styre styte subah subas subby suber subha succi sucks sucky sucre sudds sudor sudsy suede suent suers suete suets suety sugan sughs sugos suhur suids suint suits sujee sukhs sukuk sulci sulfa sulfo sulks sulph sulus sumis summa sumos sumph sumps sunis sunks sunna sunns sunup supes supra surah sural suras surat surds sured sures surfs surfy surgy surra sused suses susus sutor sutra sutta swabs swack swads swage swags swail swain swale swaly swamy swang swank swans swaps swapt sward sware swarf swart swats swayl sways sweal swede sweed sweel sweer swees sweir swelt swerf sweys swies swigs swile swims swink swipe swire swiss swith swits swive swizz swobs swole swoln swops swopt swots swoun sybbe sybil syboe sybow sycee syces sycon syens syker sykes sylis sylph sylva symar synch syncs synds syned synes synth syped sypes syphs syrah syren sysop sythe syver taals taata taber tabes tabid tabis tabla tabor tabun tabus tacan taces tacet tache tacho tachs tacks tacos tacts taels tafia taggy tagma tahas tahrs taiga taigs taiko tails tains taira taish taits tajes takas takes takhi takin takis takky talak talaq talar talas talcs talcy talea taler tales talks talky talls talma talpa taluk talus tamal tamed tames tamin tamis tammy tamps tanas tanga tangi tangs tanhs tanka tanks tanky tanna tansy tanti tanto tanty tapas taped tapen tapes tapet tapis tappa tapus taras tardo tared tares targa targe tarns taroc tarok taros tarps tarre tarry tarsi tarts tarty tasar tased taser tases tasks tassa tasse tasso tatar tater tates taths tatie tatou tatts tatus taube tauld tauon taupe tauts tavah tavas taver tawai tawas tawed tawer tawie tawse tawts taxed taxer taxes taxis taxol taxon taxor taxus tayra tazza tazze teade teads teaed teaks teals teams tears teats teaze techs techy tecta teels teems teend teene teens teeny teers teffs teggs tegua tegus tehrs teiid teils teind teins telae telco teles telex telia telic tells telly teloi telos temed temes tempi temps tempt temse tench tends tendu tenes tenge tenia tenne tenno tenny tenon tents tenty tenue tepal tepas tepoy terai teras terce terek teres terfe terfs terga terms terne terns terry terts tesla testa teste tests tetes teths tetra tetri teuch teugh tewed tewel tewit texas texes texts thack thagi thaim thale thali thana thane thang thans thanx tharm thars thaws thawy thebe theca theed theek thees thegn theic thein thelf thema thens theow therm thesp thete thews thewy thigs thilk thill thine thins thiol thirl thoft thole tholi thoro thorp thous thowl thrae thraw thrid thrip throe thuds thugs thuja thunk thurl thuya thymi thymy tians tiars tical ticca ticed tices tichy ticks ticky tiddy tided tides tiers tiffs tifos tifts tiges tigon tikas tikes tikis tikka tilak tiled tiler tiles tills tilly tilth tilts timbo timed times timon timps tinas tinct tinds tinea tined tines tinge tings tinks tinny tints tinty tipis tippy tired tires tirls tiros tirrs titch titer titis titre titty titup tiyin tiyns tizes tizzy toads toady toaze tocks tocky tocos todde toeas toffs toffy tofts tofus togae togas toged toges togue tohos toile toils toing toise toits tokay toked toker tokes tokos tolan tolar tolas toled toles tolls tolly tolts tolus tolyl toman tombs tomes tomia tommy tomos tondi tondo toned toner tones toney tongs tonka tonks tonne tonus tools tooms toons toots toped topee topek toper topes tophe tophi tophs topis topoi topos toppy toque torah toran toras torcs tores toric torii toros torot torrs torse torsi torsk torta torte torts tosas tosed toses toshy tossy toted toter totes totty touks touns tours touse tousy touts touze touzy towed towie towns towny towse towsy towts towze towzy toyed toyer toyon toyos tozed tozes tozie trabs trads tragi traik trams trank tranq trans trant trape traps trapt trass trats tratt trave trayf trays treck treed treen trees trefa treif treks trema trems tress trest trets trews treyf treys triac tride trier tries triff trigo trigs trike trild trill trims trine trins triol trior trios trips tripy trist troad troak troat trock trode trods trogs trois troke tromp trona tronc trone tronk trons trooz troth trots trows troys trued trues trugo trugs trull tryer tryke tryma tryps tsade tsadi tsars tsked tsuba tsubo tuans tuart tuath tubae tubar tubas tubby tubed tubes tucks tufas tuffe tuffs tufts tufty tugra tuile tuina tuism tuktu tules tulpa tulsi tumid tummy tumps tumpy tunas tunds tuned tuner tunes tungs tunny tupek tupik tuple tuque turds turfs turfy turks turme turms turns turnt turps turrs tushy tusks tusky tutee tutti tutty tutus tuxes tuyer twaes twain twals twank twats tways tweel tween tweep tweer twerk twerp twier twigs twill twilt twink twins twiny twire twirp twite twits twoer twyer tyees tyers tyiyn tykes tyler tymps tynde tyned tynes typal typed types typey typic typos typps typto tyran tyred tyres tyros tythe tzars udals udons ugali ugged uhlan uhuru ukase ulama ulans ulema ulmin ulnad ulnae ulnar ulnas ulpan ulvas ulyie ulzie umami umbel umber umble umbos umbre umiac umiak umiaq ummah ummas ummed umped umphs umpie umpty umrah umras unais unapt unarm unary unaus unbag unban unbar unbed unbid unbox uncap unces uncia uncos uncoy uncus undam undee undos undug uneth unfix ungag unget ungod ungot ungum unhat unhip unica units unjam unked unket unkid unlaw unlay unled unlet unlid unman unmew unmix unpay unpeg unpen unpin unred unrid unrig unrip unsaw unsay unsee unsew unsex unsod untax untin unwet unwit unwon upbow upbye updos updry upend upjet uplay upled uplit upped upran uprun upsee upsey uptak upter uptie uraei urali uraos urare urari urase urate urbex urbia urdee ureal ureas uredo ureic urena urent urged urger urges urial urite urman urnal urned urped ursae ursid urson urubu urvas users usnea usque usure usury uteri uveal uveas uvula vacua vaded vades vagal vagus vails vaire vairs vairy vakas vakil vales valis valse vamps vampy vanda vaned vanes vangs vants vaped vaper vapes varan varas vardy varec vares varia varix varna varus varve vasal vases vasts vasty vatic vatus vauch vaute vauts vawte vaxes veale veals vealy veena veeps veers veery vegas veges vegie vegos vehme veils veily veins veiny velar velds veldt veles vells velum venae venal vends vendu veney venge venin vents venus verbs verra verry verst verts vertu vespa vesta vests vetch vexed vexer vexes vexil vezir vials viand vibes vibex vibey viced vices vichy viers views viewy vifda viffs vigas vigia vilde viler villi vills vimen vinal vinas vinca vined viner vines vinew vinic vinos vints viold viols vired vireo vires virga virge virid virls virtu visas vised vises visie visne vison visto vitae vitas vitex vitro vitta vivas vivat vivda viver vives vizir vizor vleis vlies vlogs voars vocab voces voddy vodou vodun voema vogie voids voile voips volae volar voled voles volet volks volta volte volti volts volva volve vomer voted votes vouge voulu vowed vower voxel vozhd vraic vrils vroom vrous vrouw vrows vuggs vuggy vughs vughy vulgo vulns vulva vutty waacs wacke wacko wacks wadds waddy waded wader wades wadge wadis wadts waffs wafts waged wages wagga wagyu wahoo waide waifs waift wails wains wairs waite waits wakas waked waken waker wakes wakfs waldo walds waled waler wales walie walis walks walla walls wally walty wamed wames wamus wands waned wanes waney wangs wanks wanky wanle wanly wanna wants wanty wanze waqfs warbs warby wards wared wares warez warks warms warns warps warre warst warts wases washy wasms wasps waspy wasts watap watts wauff waugh wauks waulk wauls waurs waved waves wavey wawas wawes wawls waxed waxer waxes wayed wazir wazoo weald weals weamb weans wears webby weber wecht wedel wedgy weeds weeke weeks weels weems weens weeny weeps weepy weest weete weets wefte wefts weids weils weirs weise weize wekas welds welke welks welkt wells welly welts wembs wends wenge wenny wents weros wersh wests wetas wetly wexed wexes whamo whams whang whaps whare whata whats whaup whaur wheal whear wheen wheep wheft whelk whelm whens whets whews wheys whids whift whigs whilk whims whins whios whips whipt whirr whirs whish whiss whist whits whity whizz whomp whoof whoot whops whorl whort whoso whows whump whups whyda wicca wicks wicky widdy wides wiels wifed wifes wifey wifie wifty wigan wigga wiggy wikis wilco wilds wiled wiles wilga wilis wilja wills wilts wimps winds wined wines winey winge wings wingy winks winna winns winos winze wiped wiper wipes wired wirer wires wirra wised wises wisha wisht wisps wists witan wited wites withe withs withy wived wiver wives wizen wizes woads woald wocks wodge woful wojus woker wokka wolds wolfs wolly wolve wombs womby womyn wonga wongi wonks wonky wonts woods wooed woofs woofy woold wools woons woops woopy woose woosh wootz words works worms wormy worts wowed wowee woxen wrang wraps wrapt wrast wrate wrawl wrens wrick wried wrier wries writs wroke wroot wroth wryer wuddy wudus wulls wurst wuses wushu wussy wuxia wyled wyles wynds wynns wyted wytes xebec xenia xenic xenon xeric xerox xerus xoana xrays xylan xylem xylic xylol xylyl xysti xysts yaars yabas yabba yabby yacca yacka yacks yaffs yager yages yagis yahoo yaird yakka yakow yales yamen yampy yamun yangs yanks yapok yapon yapps yappy yarak yarco yards yarer yarfa yarks yarns yarrs yarta yarto yates yauds yauld yaups yawed yawey yawls yawns yawny yawps ybore yclad ycled ycond ydrad ydred yeads yeahs yealm yeans yeard years yecch yechs yechy yedes yeeds yeesh yeggs yelks yells yelms yelps yelts yenta yente yerba yerds yerks yeses yesks yests yesty yetis yetts yeuks yeuky yeven yeves yewen yexed yexes yfere yiked yikes yills yince yipes yippy yirds yirks yirrs yirth yites yitie ylems ylike ylkes ymolt ympes yobbo yobby yocks yodel yodhs yodle yogas yogee yoghs yogic yogin yogis yoick yojan yoked yokel yoker yokes yokul yolks yolky yomim yomps yonic yonis yonks yoofs yoops yores yorks yorps youks yourn yours yourt youse yowed yowes yowie yowls yowza yrapt yrent yrivd yrneh ysame ytost yuans yucas yucca yucch yucko yucks yucky yufts yugas yuked yukes yukky yukos yulan yules yummo yummy yumps yupon yuppy yurta yurts yuzus zabra zacks zaida zaidy zaire zakat zaman zambo zamia zanja zante zanza zanze zappy zarfs zaris zatis zaxes zayin zazen zeals zebec zebub zebus zedas zeins zendo zerda zerks zeros zests zetas zexes zezes zhomo zibet ziffs zigan zilas zilch zilla zills zimbi zimbs zinco zincs zincy zineb zines zings zingy zinke zinky zippo zippy ziram zitis zizel zizit zlote zloty zoaea zobos zobus zocco zoeae zoeal zoeas zoism zoist zombi zonae zonda zoned zoner zones zonks zooea zooey zooid zooks zooms zoons zooty zoppa zoppo zoril zoris zorro zouks zowee zowie zulus zupan zupas zuppa zurfs zuzim zygal zygon zymes zymic'
_OPENERS_TXT = '{"roate":[6901.9,60.13,194,5.885],"soare":[6905.7,62.06,182,5.885],"arise":[6920.0,63.47,167,5.821],"raise":[6927.9,60.74,167,5.878],"reast":[6928.1,71.43,226,5.868],"least":[6931.6,77.97,221,5.752],"raile":[6939.0,61.19,173,5.865],"slate":[6939.2,71.28,221,5.856],"artel":[6940.2,67.33,196,5.769],"slane":[6941.9,73.86,225,5.769],"irate":[6942.0,63.49,193,5.833],"salet":[6957.8,70.94,221,5.836]}'
_TURN2_TXT = '{"roate":{"18":"clips","20":"schul","26":"sleek","10":"pedal","39":"bloop","117":"cabal","11":"calms","38":"abled","120":"aback","9":"canal","90":"caman","17":"butch","21":"slink","13":"cleep","12":"cunit","119":"adore","92":"aglus","36":"manic","94":"altar","91":"damar","99":"dings","93":"pawas","15":"spiny","150":"aorta","102":"split","41":"atone","101":"brick","14":"abbey","19":"child","100":"bland","22":"enols","1":"sheel","4":"speel","2":"sling","28":"demon","85":"green","82":"feyed","88":"berth","0":"muils","30":"gulch","27":"swoln","29":"clons","81":"sculk","87":"grimy","6":"hinds","3":"pilch","84":"scuft","153":"board","75":"aback","54":"lindy","55":"dynel","57":"cumin","60":"bushy","56":"glums","144":"balms","137":"gnash","136":"lowps","126":"bravo","83":"pungs","108":"cuing","110":"pands","114":"broth","89":"attic","8":"muils","37":"acorn","45":"chaos","33":"bunch","72":"alpha","63":"dolma","135":"cundy","58":"mulch","138":"boost","107":"acrid","109":"odeon","5":"chill","25":"admin","7":"plesh","16":"delta","31":"besot","111":"snoot","97":"earth","143":"forte","141":"downy","103":"heart","78":"loath","112":"humor","118":"opera","53":"ovate","96":"party","34":"pesto","42":"quota","35":"quote","171":"unbid","172":"calmy","198":"abhor","173":"raise","201":"ratio","177":"ratty","181":"amply","184":"react","163":"nidus","166":"ficus","193":"retro","164":"dusky","189":"abide","165":"right","162":"abide","234":"roach","237":"roast","216":"candy","219":"abase","217":"giver","218":"abuse","224":"route","225":"royal","168":"rusty","23":"gleek","104":"acorn","32":"slink","113":"apart","24":"swath","86":"birch","66":"aptly","139":"tower","105":"wrath","116":"wrote"},"soare":{"18":"clink","101":"belch","20":"climb","10":"canal","36":"bloat","39":"bacon","11":"algum","38":"bundt","42":"aback","92":"ampul","90":"unity","12":"radar","9":"clint","44":"adore","17":"afire","13":"gleet","14":"carol","24":"dhuti","16":"altar","99":"gulch","15":"march","66":"balmy","95":"abide","122":"arose","120":"arson","93":"amass","117":"abase","91":"ankle","26":"bagel","19":"depth","25":"lathy","100":"lefty","1":"denet","2":"guilt","28":"helot","4":"denet","7":"feted","82":"teugh","0":"clint","27":"glint","29":"plonk","3":"tying","108":"along","81":"timps","6":"fitch","78":"board","153":"aback","54":"culty","55":"month","135":"thumb","56":"cloud","59":"fight","58":"rewth","23":"gitch","21":"clint","102":"bachs","48":"bravo","5":"pudic","84":"cuits","30":"futon","32":"bundt","37":"acorn","126":"chaos","33":"cynic","35":"chore","110":"batch","72":"alarm","69":"cobra","63":"nidal","57":"munch","137":"pilum","60":"adult","31":"feted","85":"witch","111":"digit","86":"count","83":"inept","104":"erase","109":"abbot","8":"adept","140":"arrow","139":"loser","34":"admit","136":"nosey","43":"opera","51":"ovary","47":"ovate","45":"piano","113":"prose","22":"admit","75":"roach","156":"roast","138":"about","171":"dault","175":"human","198":"above","173":"about","174":"empty","201":"savor","180":"clint","182":"thilk","188":"chant","186":"kempt","164":"pling","163":"clipt","189":"pinot","191":"month","197":"chant","195":"chant","192":"scour","167":"beech","166":"wheen","165":"butch","172":"knelt","162":"thunk","170":"shire","168":"filth","234":"soapy","220":"sober","216":"aunty","228":"solar","218":"solve","222":"sorry","169":"sperm","183":"stair","87":"usurp","112":"verso"},"arise":{"162":"flout","170":"aback","164":"blank","163":"aland","189":"donut","182":"ankle","168":"amass","198":"acrid","171":"unapt","191":"adage","209":"afire","190":"bagel","180":"nopal","199":"aider","176":"aisle","181":"alien","186":"amiss","216":"abram","217":"arena","218":"argue","242":"arise","224":"arose","219":"arson","222":"artsy","165":"ascot","166":"agent","185":"aside","81":"count","83":"latch","82":"talcy","109":"patly","110":"fling","108":"lorry","84":"plant","93":"slain","86":"culti","88":"lefty","1":"denet","10":"pined","19":"chynd","11":"bingo","2":"boult","28":"betel","4":"pluot","9":"ponty","36":"gouch","12":"shout","87":"spalt","7":"clogs","18":"clint","24":"forth","0":"mulch","27":"torch","6":"thumb","3":"pluot","29":"gouch","137":"cagot","144":"glint","135":"blond","141":"bachs","136":"tabid","55":"ceder","153":"abled","74":"compt","72":"compt","73":"debar","78":"aback","63":"adorn","56":"punto","54":"ungot","60":"clout","33":"abort","90":"natal","126":"chard","89":"lauch","117":"vatic","20":"cloth","99":"glyph","45":"blunt","8":"cloth","37":"tined","61":"ditch","35":"pouch","105":"daisy","38":"acrid","85":"knelt","91":"abled","5":"notch","143":"erase","31":"sewen","25":"exist","42":"first","46":"apnea","15":"empty","26":"acorn","114":"admit","92":"image","146":"irate","13":"adept","14":"agent","101":"admin","40":"ramen","116":"parse","62":"prose","96":"quasi","134":"raise","111":"watap","44":"rinse","39":"apron","30":"poynt","112":"human","102":"saint","113":"chant","21":"knelt","32":"perch","23":"plunk","94":"sepia","22":"adapt","50":"shire","48":"chalk","49":"skier","120":"stair","34":"verso"},"raise":{"27":"fonly","35":"butch","29":"clank","28":"plant","108":"brond","47":"ankle","33":"smalt","117":"cital","36":"alant","110":"bract","128":"afire","109":"dealt","45":"agony","118":"aider","41":"aisle","46":"alien","51":"amiss","134":"arise","116":"arose","111":"uncap","114":"batch","30":"clapt","31":"stank","50":"aside","54":"cyton","56":"gulch","55":"cyton","136":"platy","137":"aback","135":"ponty","57":"tonal","66":"bancs","59":"butch","34":"lefty","1":"denet","10":"pined","19":"chynd","11":"bingo","2":"boult","82":"beted","4":"pluot","9":"ponty","90":"glout","12":"shout","7":"clogs","18":"clint","24":"forth","0":"mulch","81":"count","6":"thumb","3":"pluot","83":"prong","126":"abled","101":"compt","99":"crypt","100":"faced","105":"aback","87":"count","63":"clapt","153":"chafe","62":"ample","20":"cloth","8":"cloth","91":"tined","88":"chops","89":"count","72":"adapt","78":"daisy","92":"dirge","58":"easel","37":"abled","5":"notch","85":"sheep","25":"exist","96":"first","60":"slept","15":"empty","26":"acorn","141":"harsh","38":"image","119":"irate","13":"adept","14":"agent","74":"admin","94":"admin","144":"nadir","143":"parse","42":"quasi","225":"blond","217":"carve","216":"lohan","234":"rainy","242":"raise","218":"range","219":"raspy","190":"lymph","163":"culty","166":"rebus","172":"dempt","181":"reign","175":"admin","170":"reuse","164":"about","180":"rhino","173":"ridge","171":"abbot","179":"rinse","174":"risky","198":"rival","189":"abhor","195":"roast","162":"outdo","168":"roost","165":"rusty","139":"safer","75":"saint","138":"satyr","32":"culti","113":"chant","21":"knelt","86":"perch","84":"poynt","23":"plunk","40":"sepia","112":"champ","22":"adapt","104":"shire","102":"chalk","39":"enact","103":"skier","93":"about","120":"stair"},"reast":{"18":"clonk","51":"aback","46":"bevel","36":"angel","11":"afoul","90":"macon","92":"aback","42":"ample","15":"spiny","91":"podal","37":"latte","45":"guild","20":"acrid","38":"cheap","9":"colin","117":"gable","118":"latch","39":"ankle","99":"blind","119":"agile","24":"chums","10":"colin","17":"angst","101":"chirp","123":"abbot","93":"apron","97":"artsy","14":"adult","12":"yulan","41":"asset","126":"brick","40":"chump","72":"lymph","153":"bland","80":"badly","54":"dwile","56":"abide","63":"pedal","65":"begat","137":"beret","135":"dormy","136":"amber","59":"beset","55":"duply","27":"indol","0":"colin","2":"login","81":"could","82":"throb","3":"plink","1":"pouch","26":"bacon","33":"clons","6":"shiso","108":"pined","83":"groin","8":"himbo","105":"abacs","87":"pubic","109":"tutor","89":"curio","30":"cline","28":"tilth","78":"acute","144":"abhor","21":"plonk","35":"bough","29":"elven","127":"cacti","110":"every","114":"porch","116":"crest","74":"admin","73":"caddy","64":"dumpy","60":"adage","4":"mouch","47":"acorn","132":"erase","112":"actor","31":"pleon","58":"fatty","96":"harsh","13":"nymph","155":"heart","62":"heist","32":"whelp","19":"abhor","111":"whirr","16":"patsy","57":"sieve","5":"pinch","171":"bidon","198":"carve","204":"raise","174":"raspy","172":"ratio","234":"amply","236":"react","225":"glyph","216":"liver","219":"rebus","218":"album","221":"reset","217":"abhor","222":"reuse","162":"humid","189":"diver","164":"right","195":"rinse","192":"risen","165":"risky","191":"rivet","180":"roach","188":"roast","170":"roost","163":"rotor","190":"route","166":"rusty","120":"human","94":"amply","48":"delph","23":"alien","129":"bench","102":"lymph","84":"scoup","66":"sedan","138":"curve","86":"hippo","49":"glike","104":"smart","22":"plink","103":"stair","130":"stare","25":"stash","85":"comfy","154":"teary","79":"tease","61":"tense","145":"terra","142":"terse","34":"these","100":"claim","7":"tipsy","88":"torso","106":"trash","141":"verse"},"least":{"18":"grind","51":"acorn","46":"corgi","36":"marge","11":"tapir","9":"caron","117":"anger","42":"carom","15":"gimpy","10":"canty","37":"three","45":"drunk","20":"cairn","38":"cigar","92":"above","90":"nicol","120":"abase","99":"clink","119":"cabal","91":"rotan","118":"alter","24":"chump","17":"angst","12":"purin","16":"artsy","14":"abide","39":"arene","41":"asset","93":"nodal","40":"chump","72":"hardy","80":"abbey","54":"rindy","56":"brief","63":"cobra","65":"begat","135":"brill","55":"rhody","59":"beset","136":"betel","108":"clied","27":"diner","0":"crony","2":"groin","81":"bourd","1":"north","3":"mucin","126":"grind","107":"blast","114":"abhor","87":"floss","82":"broil","83":"clung","26":"birch","8":"torus","6":"chimb","28":"tutor","30":"rhine","78":"cease","21":"chirk","33":"porch","35":"cigar","105":"chess","110":"field","29":"erned","155":"dealt","73":"chard","144":"pyran","145":"dumpy","60":"dirge","4":"roomy","127":"elate","109":"touch","47":"enact","31":"preon","128":"exalt","123":"false","58":"fatty","13":"harpy","74":"abhor","62":"heist","113":"bleep","198":"gybed","171":"acorn","204":"lapse","177":"lasso","172":"latch","199":"abate","234":"creek","236":"leant","240":"lease","242":"least","216":"every","217":"lefty","225":"legal","189":"viner","164":"light","162":"corny","190":"lithe","180":"llama","181":"loath","165":"locus","163":"lofty","195":"loose","192":"loser","168":"lousy","166":"lusty","153":"abort","32":"punch","96":"palsy","57":"rieve","101":"plait","5":"rhino","102":"chill","94":"salty","129":"scale","23":"champ","48":"runch","84":"gully","66":"sedan","104":"shalt","111":"flimp","49":"grike","130":"slate","85":"abbot","86":"ample","95":"splat","22":"prink","103":"stalk","25":"stash","121":"steal","112":"abbey","79":"tease","61":"tense","64":"terra","19":"birch","34":"these","7":"abhor","100":"trail","141":"welsh"},"raile":{"27":"scath","29":"scath","28":"stand","108":"crops","47":"abase","31":"spect","117":"cinct","36":"staun","110":"angst","33":"stomp","128":"afire","30":"fonts","109":"beted","53":"agile","45":"agony","118":"aider","44":"aisle","111":"octal","112":"acorn","32":"edges","48":"aback","49":"alien","50":"alike","35":"spank","39":"antas","54":"ponty","56":"chugs","60":"midst","58":"bavin","136":"empty","139":"bilgy","57":"syncs","137":"aback","135":"ponty","63":"canst","66":"aback","1":"tenes","10":"dints","19":"shunt","4":"beset","14":"badge","8":"about","7":"swept","82":"sheet","17":"bible","9":"ponty","15":"delfs","11":"mungs","90":"stoun","113":"badge","21":"conks","3":"souct","5":"sound","85":"cloud","84":"gloop","0":"musth","2":"conus","83":"ponts","126":"abate","101":"pacts","99":"skimp","100":"decor","93":"aback","81":"count","24":"qubit","6":"dolly","87":"doucs","62":"edict","55":"notch","153":"chafe","138":"aback","18":"sowth","20":"touns","91":"minds","12":"tongs","78":"daily","72":"stept","34":"adapt","13":"pinto","92":"dirge","105":"fudge","142":"early","23":"cedes","40":"email","26":"bushy","59":"shunt","16":"awful","94":"delve","120":"craft","103":"flier","102":"angst","96":"girly","38":"image","119":"irate","140":"large","74":"admin","37":"media","144":"nadir","22":"plied","225":"blond","217":"carve","216":"phony","234":"rainy","236":"raise","222":"rally","219":"ralph","218":"range","190":"champ","196":"realm","166":"bevel","163":"coted","172":"fends","193":"agony","181":"reign","175":"relic","169":"reply","164":"scout","180":"rhino","173":"ridge","179":"rifle","171":"ascot","201":"rival","189":"aback","162":"boody","192":"royal","129":"trial","42":"villa","51":"voila"},"slate":{"18":"grind","101":"beech","26":"bring","10":"damar","12":"pitot","9":"caron","11":"cairn","37":"rangy","92":"crimp","90":"missy","17":"acute","20":"grump","21":"prick","13":"treed","39":"taint","36":"moray","38":"aping","119":"abled","72":"prick","63":"auloi","67":"bicep","65":"anvil","64":"kreng","66":"abaft","99":"crags","15":"carpi","93":"abbot","91":"aback","94":"asset","14":"atone","45":"curia","117":"basal","98":"batch","19":"derby","103":"abbey","1":"nidor","4":"treed","28":"neper","29":"bingo","7":"pinch","85":"ceres","31":"wheel","0":"crony","3":"corni","27":"grody","2":"crudo","6":"yourn","81":"mucho","74":"bring","156":"blast","55":"eider","136":"bless","54":"bunco","135":"bluff","60":"blitz","56":"eikon","57":"brief","102":"birch","84":"trout","8":"curio","30":"guyot","82":"rohes","83":"rosin","153":"chaos","58":"aback","137":"close","5":"chirp","49":"deign","25":"admin","43":"delta","87":"dogma","16":"earth","118":"easel","40":"fumet","80":"elate","62":"elite","46":"crimp","22":"bench","33":"filth","96":"nymph","112":"islet","41":"lathe","44":"latte","128":"lease","127":"leash","130":"least","47":"leave","34":"lefty","32":"attic","51":"loath","108":"about","110":"abode","109":"loser","114":"lusty","88":"batty","75":"plait","126":"psalm","198":"hydro","172":"newer","174":"privy","204":"salty","200":"salve","171":"roupy","173":"sauce","179":"saute","207":"child","209":"scale","180":"chomp","183":"drink","182":"churn","164":"porch","166":"mpret","162":"unrip","189":"pulik","165":"korun","163":"hewer","210":"allot","190":"impel","168":"epoxy","188":"skate","234":"acorn","237":"slant","242":"slate","217":"sleek","220":"sleet","218":"acrid","216":"nkosi","222":"sloth","193":"adapt","191":"smile","170":"blimp","192":"atoll","201":"splat","185":"giver","212":"stale","175":"admit","202":"steal","167":"brink","194":"stole","186":"swath","104":"tease","86":"abhor","23":"trace","48":"trail","42":"waltz","24":"wrath"},"artel":{"162":"ngaio","165":"doabs","174":"agate","168":"angst","171":"spout","189":"acorn","169":"abbey","198":"aback","207":"actor","192":"afoul","172":"abbot","164":"axion","213":"after","166":"aping","163":"gooby","195":"abide","190":"alarm","202":"alert","208":"altar","214":"alter","170":"angel","180":"antic","181":"aptly","216":"borms","219":"again","234":"artsy","177":"asset","173":"atoll","201":"avert","81":"canso","84":"snack","82":"spicy","89":"bench","114":"mangy","115":"baggy","83":"sonic","111":"peach","108":"corny","93":"scatt","99":"himbo","102":"bathe","3":"seine","12":"shent","15":"bunds","4":"bogie","42":"egret","30":"nurse","39":"torsi","26":"abhor","8":"bedew","6":"mincy","0":"cions","9":"cuish","1":"coifs","27":"hocus","36":"shout","18":"bodhi","85":"space","112":"leafy","91":"slant","94":"peals","7":"bunde","10":"foist","34":"voips","28":"courb","37":"blurt","90":"chins","33":"powns","138":"aback","135":"binds","137":"bifid","60":"fidge","57":"doups","54":"guimp","56":"guild","63":"tonus","66":"topic","21":"cupid","96":"acrid","87":"choke","117":"tipsy","110":"miros","132":"beech","2":"music","13":"duple","31":"belle","144":"tinct","147":"cadge","62":"cruel","86":"cupid","51":"mound","5":"whims","55":"dryly","120":"beach","105":"eaten","48":"berry","23":"extol","129":"extra","101":"bacon","113":"again","104":"ample","16":"aisle","109":"polar","69":"about","19":"hotly","45":"armor","88":"laden","100":"latch","133":"later","103":"lathe","22":"lithe","24":"acorn","32":"peril","126":"abbey","35":"above","92":"abode","95":"steal","17":"steel","11":"still","29":"swirl","123":"ample","146":"abide","65":"troll","64":"truly","38":"twirl","127":"ultra","20":"until","97":"valet"},"slane":{"18":"chirt","101":"beech","20":"brick","10":"carat","9":"toric","11":"garbo","37":"pedal","92":"crisp","90":"tipsy","12":"racon","36":"toric","21":"cebid","16":"abate","38":"light","15":"typic","119":"abled","72":"crimp","63":"about","64":"crept","65":"aback","67":"aback","66":"align","71":"alone","69":"along","99":"broch","40":"lapel","13":"vexer","41":"aback","93":"abbot","14":"acrid","39":"tunic","94":"ashen","91":"aback","17":"atone","45":"fruit","117":"assay","19":"hydro","100":"abbey","1":"droit","4":"diner","7":"beefy","28":"bever","29":"bigot","82":"hurst","0":"torch","27":"dorty","5":"mucid","3":"cunit","2":"toric","84":"abbot","74":"embed","78":"gopak","153":"bachs","55":"feued","61":"blend","136":"bless","54":"courb","60":"fight","135":"bluff","56":"bigot","57":"aback","81":"crout","8":"croup","6":"griot","24":"digit","83":"torch","62":"clone","137":"close","30":"folio","26":"crane","46":"lefty","86":"audio","118":"easel","58":"elfin","22":"enact","31":"liken","102":"gnash","109":"abbot","23":"knave","52":"leant","49":"learn","128":"lease","127":"leash","47":"leave","108":"about","110":"abode","32":"aback","33":"lying","25":"meant","120":"nasal","85":"audit","75":"plain","80":"plane","126":"psalm","198":"today","172":"kempt","177":"saint","201":"salon","200":"salve","174":"abbot","175":"abled","171":"purty","173":"sauce","207":"illth","209":"actor","180":"mirth","186":"adapt","182":"dhikr","170":"epoch","169":"acrid","165":"crown","162":"chirt","189":"pulli","164":"virtu","163":"hewer","166":"creme","167":"chirp","190":"impel","168":"ought","234":"slack","237":"slain","240":"slang","236":"slate","217":"adapt","218":"acrid","216":"mopsy","222":"again","191":"abbot","183":"alike","210":"snail","185":"snake","199":"steal","87":"using"},"irate":{"18":"clops","20":"schul","26":"glops","10":"bedel","12":"sonly","36":"lorry","92":"damns","11":"balds","39":"sorry","9":"sonly","117":"ricin","17":"butch","21":"clast","13":"cleep","90":"colin","93":"taint","38":"cargo","119":"afire","40":"leech","99":"slung","118":"aider","45":"dhows","91":"abase","37":"palsy","96":"alibi","42":"apron","48":"stuck","63":"adown","64":"bemad","65":"argue","146":"arise","66":"artsy","14":"abbey","15":"pansy","102":"adapt","47":"aping","19":"badly","46":"lorry","22":"enols","1":"leben","85":"feist","4":"speel","82":"dynel","83":"sling","2":"conus","31":"motet","28":"leves","34":"berth","81":"sonly","84":"spilt","108":"coils","114":"badge","87":"noisy","0":"plush","3":"chubs","27":"mochy","30":"burst","6":"mulsh","29":"conus","74":"cezve","153":"began","72":"cowps","55":"cedes","144":"briar","137":"dumpy","135":"clomp","136":"debar","56":"ponds","54":"pownd","60":"abbot","57":"tapus","62":"brute","8":"bloom","126":"abhor","109":"rinds","75":"chapt","80":"crate","58":"chest","86":"child","25":"admin","88":"deity","16":"delta","7":"plesh","110":"shrug","138":"donut","43":"earth","89":"humus","100":"email","5":"eensy","111":"chest","35":"forte","33":"downy","141":"fritz","67":"adage","49":"abort","162":"briny","172":"ideal","165":"acorn","190":"afoul","171":"iliac","182":"image","164":"imbue","163":"impel","189":"incur","166":"agent","193":"inert","192":"intro","242":"irate","216":"irony","24":"loath","112":"admit","120":"ratio","23":"gleek","129":"stair","50":"stare","32":"agree","77":"trace","156":"adult","147":"triad","140":"aback","139":"tried","143":"trite","59":"above","78":"wrath"},"salet":{"27":"brond","111":"braai","31":"track","33":"incur","29":"croup","30":"beard","51":"abled","108":"crabs","28":"again","32":"pecan","38":"fling","36":"corni","34":"after","39":"gnarl","45":"allay","120":"abase","41":"pecan","42":"alien","47":"allot","37":"artic","43":"alter","110":"brace","109":"aback","114":"ashen","116":"asset","54":"corny","57":"cumin","63":"banak","69":"nymph","60":"cymar","78":"baler","72":"buyer","144":"aback","135":"crimp","139":"batch","55":"boric","58":"abase","113":"abbey","3":"drone","5":"ridic","8":"cerne","21":"himbo","4":"trice","89":"apron","16":"batch","15":"livor","12":"deice","6":"rindy","0":"crony","2":"groin","18":"dough","1":"north","81":"mucho","119":"blast","93":"afoot","9":"courd","90":"boeuf","10":"afoul","11":"clung","83":"moria","87":"rumor","66":"creme","62":"cadet","56":"touch","61":"creek","138":"caper","84":"rhone","86":"quich","117":"chals","14":"bleed","48":"angry","49":"delta","7":"tutor","82":"gourd","150":"easel","50":"eclat","40":"ample","13":"bitty","88":"ester","85":"troth","156":"false","64":"acorn","65":"fault","24":"afire","26":"filet","19":"filth","17":"fleet","75":"blush","136":"nymph","107":"islet","147":"lapse","70":"later","67":"abate","122":"least","96":"loser","91":"lusty","153":"palsy","20":"pilot","102":"pulse","225":"sadly","222":"safer","218":"saint","234":"avian","235":"salty","237":"salve","216":"copsy","217":"satin","219":"sauce","220":"saute","198":"chill","201":"scale","189":"cramp","191":"champ","192":"spard","165":"prink","167":"acorn","162":"unrip","171":"prink","164":"rhino","168":"hewer","166":"cumin","200":"shalt","170":"sheet","174":"chime","180":"adult","163":"dormy","193":"drake","202":"abate","177":"adept","179":"sleet","176":"adapt","172":"abbot","207":"solar","183":"solve","173":"spilt","209":"splat","182":"split","190":"prink","199":"stalk","169":"acrid","178":"steel","175":"stole","194":"sweat","73":"aglow","112":"tease","22":"tilde","80":"valet","137":"waist"},"snare":{"18":"clift","101":"belch","20":"glede","10":"cleat","9":"doilt","12":"pilot","11":"balti","15":"comfy","92":"ampul","90":"tipsy","42":"aback","36":"taiga","17":"abide","13":"gleet","45":"dight","37":"vagal","14":"camel","24":"dhuti","16":"aptly","38":"camel","99":"mulch","64":"abled","67":"anger","65":"agile","69":"angry","144":"angst","63":"about","39":"gonad","40":"admin","95":"abide","120":"arson","93":"amass","118":"ashen","91":"abyss","26":"bagel","117":"amity","19":"depth","25":"depth","100":"lefty","1":"doilt","28":"bidon","2":"doilt","4":"dicot","7":"reedy","82":"thees","0":"touch","29":"punch","27":"couth","3":"clout","108":"about","81":"moist","6":"choil","32":"croup","23":"gitch","21":"clipt","48":"debit","102":"batch","5":"topic","30":"hyoid","84":"crout","8":"abbot","83":"mogul","33":"abbot","50":"crane","85":"retch","86":"touch","110":"abode","31":"pored","73":"enact","55":"field","137":"ensue","58":"befit","61":"entry","104":"erase","35":"genre","153":"gnash","56":"admit","74":"inane","54":"clout","57":"incur","60":"intro","72":"knack","46":"leant","52":"learn","109":"nosey","113":"nurse","136":"onset","47":"plane","41":"range","22":"admit","112":"resin","171":"dault","175":"whelp","198":"about","173":"about","202":"saner","174":"pouty","180":"thilk","182":"klutz","207":"plant","188":"batch","186":"kempt","191":"pinch","190":"tempi","189":"guilt","162":"thiol","164":"moult","170":"pitch","195":"botch","165":"butch","167":"beech","166":"throw","199":"sedan","163":"clept","172":"admit","168":"mouth","193":"siren","234":"aback","236":"snake","242":"snare","240":"snarl","226":"sneak","220":"sneer","218":"snide","216":"awful","224":"snore","222":"snort","201":"sonar","169":"sperm","183":"stair","196":"stern","87":"usurp"},"taser":{"27":"colin","39":"delph","111":"plant","33":"allay","108":"apiol","29":"cibol","30":"gland","109":"court","36":"clamp","28":"brond","110":"actor","31":"beard","116":"after","34":"agree","35":"abide","48":"aisle","112":"chirt","117":"clank","40":"acorn","46":"arson","118":"swamp","42":"ashen","45":"assay","132":"asset","54":"bilgy","57":"gulch","60":"gonch","62":"lumpy","58":"cable","55":"piony","72":"lings","156":"batch","135":"clift","138":"alpha","120":"klett","3":"leone","84":"child","87":"limbo","88":"again","4":"deice","85":"count","105":"annul","6":"indol","0":"colin","81":"hoing","1":"bound","82":"biont","18":"himbo","12":"clone","9":"plink","8":"lindy","90":"mouch","37":"champ","7":"cupid","10":"scoup","91":"sorus","24":"bused","141":"camel","136":"aptly","143":"leech","66":"clasp","32":"abide","93":"loupe","2":"hilum","13":"pouch","94":"acorn","63":"nould","5":"cloud","89":"hound","99":"dimly","139":"earth","78":"easel","21":"abyss","98":"ester","56":"naval","61":"admin","64":"harsh","153":"alpha","96":"dwelt","26":"wimpy","75":"masse","83":"motor","67":"parse","144":"alien","102":"pesto","73":"raspy","106":"reset","22":"resin","25":"risen","19":"risky","100":"rusty","71":"safer","146":"satyr","147":"saute","65":"savor","11":"scour","16":"beech","15":"whelp","17":"wheep","41":"champ","38":"acorn","119":"stair","121":"stare","216":"bliny","219":"table","222":"taken","224":"ample","218":"tapir","217":"tardy","237":"taste","234":"tasty","192":"aback","193":"award","201":"tease","165":"chide","168":"indow","167":"tenor","174":"abhor","175":"terse","183":"testy","189":"lownd","166":"piece","162":"pingo","163":"ghoul","169":"abide","190":"limit","170":"bigot","171":"tipsy","198":"toast","172":"about","199":"trash","164":"tumor","20":"visor","126":"vista"},"earst":{"27":"colin","114":"beach","109":"cloth","108":"aland","29":"flong","36":"brond","38":"courd","33":"chams","45":"limbo","37":"plica","110":"chelp","117":"beard","118":"cried","126":"agree","111":"snick","119":"glare","28":"linty","35":"bacon","46":"aorta","123":"arise","39":"pokal","43":"artsy","32":"black","30":"scail","113":"asset","54":"bilgy","135":"lunge","144":"pygal","153":"belch","72":"lymph","57":"indol","139":"bunch","55":"cibol","136":"bathe","116":"badly","81":"bidon","83":"neeld","101":"beret","99":"geode","100":"abate","86":"pleon","82":"tilth","0":"colin","2":"login","18":"mucho","19":"chimb","3":"plink","1":"pouch","87":"clone","6":"shiso","90":"deice","9":"doing","11":"groin","8":"himbo","42":"abacs","15":"pubic","10":"munch","91":"tutor","20":"burnt","26":"abbot","84":"plink","137":"abled","63":"bidon","56":"thing","74":"carat","145":"chalk","141":"ample","89":"begun","92":"niece","96":"coupe","98":"crest","17":"torus","105":"pouch","60":"lying","4":"mouch","225":"eager","216":"eagle","234":"early","235":"earth","219":"easel","217":"eaten","226":"eater","162":"indol","191":"acorn","164":"alive","180":"eerie","182":"egret","190":"elate","171":"abbey","163":"acute","189":"admin","165":"ensue","172":"abhor","204":"erase","173":"acorn","192":"essay","175":"ester","166":"ethos","170":"exist","199":"extra","85":"poilu","78":"harsh","58":"glyph","93":"newie","159":"parse","73":"adapt","61":"patsy","5":"pinch","150":"raise","66":"raspy","64":"abhor","95":"reset","12":"shown","44":"roast","13":"amity","147":"safer","59":"saint","138":"salve","67":"satyr","120":"champ","48":"amity","102":"cutie","21":"pubic","14":"epoch","112":"skald","41":"smart","31":"flank","40":"stair","121":"stare","34":"stash","94":"abhor","49":"amply","22":"strip","23":"strut","115":"tease","88":"abhor","127":"terra","106":"terse","7":"tipsy","25":"torso","16":"truss","62":"waist"},"tares":{"27":"colin","31":"spade","111":"plant","33":"allay","108":"apiol","36":"brond","30":"gland","117":"chana","29":"black","45":"limbo","39":"beard","123":"after","51":"agree","42":"abide","120":"chirt","109":"clast","126":"aorta","40":"spahi","37":"scalp","118":"midst","34":"ashen","28":"chalk","115":"asset","54":"bilgy","57":"gulch","60":"gonch","69":"pygal","75":"brace","72":"lymph","55":"pylon","56":"basis","139":"bunch","135":"clift","138":"alpha","112":"klett","3":"leone","84":"child","87":"limbo","105":"beret","21":"decoy","102":"abase","88":"pluot","6":"indol","0":"colin","81":"hoing","18":"mucho","99":"bingy","1":"plink","5":"aback","2":"logic","15":"dingo","9":"doing","90":"biont","82":"gouch","38":"aback","12":"deice","10":"chino","93":"court","100":"about","7":"whelp","141":"camel","63":"bidon","153":"adapt","150":"leech","58":"clasp","85":"spilt","4":"clone","24":"abhor","14":"adept","94":"acorn","11":"acrid","91":"hoist","22":"house","96":"dough","156":"earth","61":"easel","97":"actor","86":"ethos","48":"feral","13":"phone","78":"alpha","73":"harsh","136":"phony","16":"shown","76":"parse","67":"raise","66":"range","64":"raspy","144":"ratio","70":"safer","145":"satyr","46":"amity","25":"cheer","19":"bushy","121":"stare","127":"amply","216":"bliny","219":"table","222":"taken","231":"ample","225":"tapir","234":"tardy","220":"taste","217":"tasty","192":"aback","201":"adage","193":"tease","165":"chide","168":"indow","174":"piece","166":"agony","210":"terra","184":"terse","189":"lownd","162":"pingo","171":"hokum","186":"three","180":"abbot","198":"limit","177":"bigot","163":"tipsy","190":"toast","181":"torso","182":"torus","199":"trash","173":"truss","172":"trust","20":"virus"},"saner":{"27":"clout","111":"blase","30":"plate","33":"abbey","29":"cibol","28":"droit","108":"chals","37":"grind","36":"cling","31":"fract","35":"abled","39":"along","34":"agree","42":"alien","44":"anger","117":"angst","51":"annex","45":"allot","40":"agile","112":"abbot","118":"arson","109":"batch","123":"ashen","114":"askew","63":"tulip","57":"gulch","54":"culty","60":"cloth","62":"typal","72":"cymol","58":"cable","64":"abbey","135":"tipsy","144":"abate","138":"thump","3":"doilt","6":"doilt","12":"leone","21":"humic","7":"cupid","4":"court","87":"abide","0":"touch","18":"choil","1":"doilt","90":"abase","84":"chout","9":"lotic","81":"moist","8":"viold","24":"limbo","99":"bonus","13":"pound","10":"droit","82":"crout","75":"aglow","55":"potch","32":"abide","2":"mufti","15":"kitul","85":"pouch","5":"cloud","102":"dense","26":"dimly","20":"abide","141":"easel","69":"extol","93":"abode","17":"width","89":"moult","56":"rival","22":"genre","16":"adept","61":"harem","136":"amass","11":"incur","47":"lunar","74":"manor","65":"nadir","66":"naive","96":"abbot","94":"nurse","78":"panel","153":"pansy","139":"parse","48":"penal","70":"ramen","73":"ranch","76":"range","49":"renal","25":"renew","88":"reset","103":"rinse","97":"risen","216":"doula","224":"safer","225":"abbot","219":"about","234":"sandy","242":"saner","218":"satyr","189":"clamp","192":"stalk","198":"plant","193":"batch","190":"mpret","174":"whipt","171":"knout","162":"thiol","165":"clipt","166":"ouphe","172":"botch","164":"scour","169":"acute","163":"thorp","201":"aback","177":"amend","183":"acrid","170":"throw","194":"champ","168":"whelp","186":"sinew","178":"siren","202":"snare","199":"snarl","179":"sneer","175":"snore","191":"abbot","209":"sonar","180":"abbey","23":"tenor","83":"visor"},"taler":{"27":"shiny","30":"shand","111":"stang","33":"angst","108":"scand","29":"urban","51":"abled","109":"swapt","28":"crons","110":"actor","31":"brack","117":"spoil","36":"cions","116":"after","39":"glide","45":"allay","34":"agree","35":"abide","37":"moria","121":"alert","42":"alien","126":"allot","119":"altar","125":"alter","114":"asset","112":"chart","54":"sycon","57":"chugs","63":"bingy","69":"nymph","62":"pygmy","80":"baler","72":"synod","58":"birch","55":"chynd","138":"bunch","135":"chips","3":"seine","84":"duits","87":"sound","21":"boule","88":"agree","4":"suede","85":"souct","96":"blush","15":"bidon","12":"diols","6":"mincy","0":"cions","81":"hoist","18":"foils","1":"coign","82":"bousy","40":"began","120":"peals","9":"coins","90":"gouts","17":"voips","10":"coils","91":"blurt","8":"winds","7":"spend","66":"cedes","141":"admin","60":"choke","136":"aptly","64":"carol","143":"beech","32":"depth","2":"misch","41":"clear","93":"flimp","13":"amply","20":"color","16":"pubic","5":"acrid","48":"delay","129":"delta","89":"motts","67":"early","139":"earth","75":"blush","144":"afoul","56":"mynas","26":"abide","105":"aisle","99":"about","38":"flair","11":"floor","24":"golem","61":"admin","65":"labor","71":"lager","152":"later","147":"lathe","14":"lemur","47":"amass","83":"motor","73":"rally","49":"relax","22":"relic","153":"salty","137":"satyr","216":"sinky","228":"table","222":"taken","224":"ample","234":"tally","218":"tapir","217":"tardy","219":"taste","192":"aback","193":"award","165":"seine","168":"denim","167":"tenor","166":"piece","189":"gonad","162":"pingo","163":"shout","169":"abide","190":"midst","198":"adorn","170":"bigot","183":"tilde","174":"title","177":"towel","199":"abide","172":"abort","180":"tulip","164":"tumor","118":"ultra","159":"valet","74":"valor"},"later":{"27":"shiny","30":"shand","39":"scent","33":"angst","36":"suint","29":"urban","114":"admin","37":"scatt","28":"crons","47":"actor","31":"brack","117":"spoil","108":"clons","53":"after","111":"gland","34":"agree","35":"abide","109":"moria","121":"alert","128":"altar","134":"alter","45":"acorn","126":"acorn","46":"artsy","42":"asset","40":"tract","54":"sycon","57":"chugs","135":"idyls","141":"ganch","62":"pygmy","143":"baler","58":"birch","55":"chynd","66":"bunch","72":"comby","75":"bathe","3":"seine","12":"shent","15":"bunds","84":"wills","16":"beret","4":"suede","13":"souce","105":"abhor","87":"dimbo","6":"mincy","0":"cions","9":"cuish","81":"coils","1":"coign","10":"shout","18":"bodhi","112":"gyral","120":"clasp","90":"slipt","89":"fluid","82":"diols","91":"abort","8":"winds","7":"spend","21":"cupid","138":"bumfs","63":"tiyns","69":"acrid","60":"choke","64":"adapt","136":"abhor","80":"beech","32":"depth","2":"misch","113":"clear","93":"esile","85":"acrid","83":"about","88":"pubic","5":"acrid","26":"mound","139":"early","67":"earth","78":"eaten","22":"berry","17":"tough","102":"extol","49":"extra","153":"fatal","144":"folly","56":"mynas","129":"ample","96":"first","110":"amass","61":"admin","99":"hotly","19":"intro","222":"abide","218":"labor","219":"acrid","224":"lager","216":"abhor","220":"large","217":"larva","234":"latch","242":"later","237":"lathe","192":"shake","201":"angst","193":"learn","165":"erode","166":"leery","174":"lefty","167":"lemur","170":"sieve","168":"binge","171":"affix","189":"allay","162":"piony","183":"lithe","198":"loath","163":"acrid","191":"lunar","20":"album","24":"acorn","73":"ratio","74":"satyr","38":"stair","147":"table","71":"ample","65":"tapir","14":"tenor","118":"abide","11":"tumor","127":"ultra","150":"valet","137":"valor"},"strae":{"3":"colin","86":"lauch","32":"bacha","4":"balmy","30":"tacit","12":"bidon","5":"gland","39":"tract","84":"laics","21":"campy","31":"eland","14":"drunk","40":"leech","23":"aback","7":"delph","13":"palmy","8":"algae","6":"nicol","42":"abide","111":"catty","48":"adapt","95":"abide","24":"limbo","93":"abacs","120":"abbot","85":"aback","87":"aback","112":"beefy","57":"atoll","59":"atone","113":"batch","1":"leben","28":"flied","34":"chelp","2":"doing","46":"bagel","19":"bunch","109":"queen","0":"colin","27":"hoing","18":"mucho","45":"fowth","81":"misos","82":"plush","33":"potin","10":"cider","9":"doing","36":"biont","108":"gismo","20":"genip","16":"cebid","15":"rigor","11":"pound","90":"bucko","38":"topic","126":"about","29":"build","51":"carat","83":"linum","41":"cacti","37":"rimer","91":"pilus","118":"askew","117":"trout","101":"pouch","22":"alpha","49":"earth","88":"essay","64":"abhor","55":"ethic","136":"ethos","56":"etude","25":"feral","47":"forte","43":"adage","102":"harsh","54":"itchy","104":"parse","92":"about","165":"plonk","175":"safer","192":"fault","168":"abled","167":"delph","201":"satyr","194":"aback","174":"pawky","176":"bench","164":"cling","190":"whelp","162":"plink","173":"pinch","171":"winch","189":"pinch","186":"amity","182":"beech","181":"bunch","180":"bushy","169":"acorn","163":"whelp","166":"sepia","172":"wheep","178":"champ","198":"epoch","191":"blimp","177":"acorn","195":"splat","219":"plink","221":"gavel","228":"abort","230":"stare","223":"dimly","217":"abled","226":"steer","216":"knout","218":"knoll","227":"store","225":"amity","240":"amply","234":"strip","196":"sweat","110":"abhor","128":"terse","100":"verso","99":"virus"},"carse":{"108":"flint","35":"beast","29":"gland","28":"aland","27":"aloin","36":"droit","33":"smalt","117":"ascot","126":"acrid","110":"abled","38":"draft","37":"debag","47":"agree","32":"stulm","45":"armor","44":"abbot","39":"moult","42":"baths","111":"plunk","31":"stank","30":"plant","135":"timon","56":"gulph","54":"linty","55":"notch","64":"empty","74":"barge","72":"thorp","57":"lysin","138":"basic","59":"thumb","109":"plant","34":"lefty","82":"bedel","1":"doilt","2":"built","19":"debut","4":"spilt","0":"point","99":"about","18":"fowth","3":"pluot","7":"goeth","6":"shiso","81":"piton","10":"denet","9":"donut","20":"genip","119":"abate","11":"punto","90":"orbit","15":"doubt","24":"abbot","216":"blind","218":"abbot","217":"aglow","225":"cairn","226":"caper","234":"abbot","236":"carve","221":"caste","224":"cause","197":"cease","199":"bleak","163":"event","191":"chafe","189":"plank","198":"droit","192":"chaos","195":"alpha","190":"adult","172":"dreer","169":"chess","162":"ulmin","164":"hound","171":"prion","173":"amend","170":"afoul","207":"circa","181":"corer","180":"anvil","200":"event","204":"crash","178":"cress","177":"about","188":"curse","182":"curve","63":"poind","60":"spilt","137":"dance","91":"donut","8":"tophi","83":"onium","84":"toils","16":"adapt","73":"empty","58":"easel","5":"point","13":"sewen","136":"facet","62":"afoul","155":"farce","46":"feral","101":"force","78":"harsh","26":"heron","144":"macro","153":"march","100":"mercy","80":"parse","92":"about","17":"about","145":"racer","71":"raise","65":"range","66":"abbey","118":"abate","12":"thunk","67":"safer","140":"sauce","113":"scale","122":"scare","120":"scarf","86":"alone","85":"scent","95":"score","93":"scorn","129":"scram","104":"scree","103":"screw","102":"scrub","22":"aider","23":"agape","41":"chant","40":"champ","14":"whipt","21":"bigot","48":"amply","25":"verso"},"orate":{"18":"clips","20":"schul","26":"sleek","10":"pedal","93":"blood","117":"calmy","11":"calms","92":"abled","120":"abbot","9":"canal","36":"carpi","17":"butch","21":"slink","13":"cleep","12":"cunit","119":"adore","38":"barfs","90":"colon","40":"leech","37":"palsy","45":"whids","39":"parry","15":"spiny","123":"aorta","48":"attic","144":"admin","64":"bemad","65":"argue","146":"arose","63":"abbey","66":"abide","95":"atone","47":"aping","14":"abbey","19":"child","46":"lorry","22":"enols","1":"sheel","4":"speel","2":"sling","82":"cymol","31":"hetes","28":"dines","34":"berth","0":"muils","84":"incus","81":"snood","83":"clons","27":"shily","33":"bough","6":"hinds","3":"pilch","30":"shirt","126":"aback","102":"aback","87":"mulsh","110":"crush","109":"lowps","74":"cezve","72":"bings","153":"bravo","55":"clied","56":"dimps","54":"bling","135":"pownd","137":"pands","141":"broth","57":"spicy","62":"attic","8":"muils","91":"cameo","99":"comfy","108":"churn","85":"metol","111":"smoot","75":"clipt","80":"acrid","136":"credo","58":"cedes","29":"sprig","5":"chill","25":"admin","7":"plesh","16":"delta","138":"tulsi","43":"earth","116":"forte","114":"downy","60":"fritz","67":"adage","49":"abort","105":"loath","112":"matey","172":"aback","164":"ovine","189":"occur","174":"octal","166":"acorn","190":"admin","162":"admin","171":"offal","163":"olden","191":"ombre","199":"opera","165":"adage","219":"orbit","217":"order","225":"organ","193":"attic","207":"ovary","188":"ovate","42":"apron","88":"pesto","96":"quota","89":"quote","129":"roast","23":"gleek","50":"stare","86":"slink","113":"store","24":"swath","32":"agree","77":"trace","59":"basic","140":"trope","78":"wrath","143":"wrote"},"stare":{"18":"clonk","101":"beach","47":"bevel","10":"clean","36":"tacit","12":"parol","11":"anglo","42":"abort","92":"ampul","90":"layin","15":"mincy","39":"pilot","38":"batch","20":"guild","45":"cling","37":"cleep","9":"colin","17":"abide","40":"latch","14":"carol","13":"celeb","24":"duchy","43":"altar","99":"chals","117":"tipsy","51":"aback","95":"abide","93":"amass","120":"artsy","91":"aglow","118":"asset","63":"atoll","65":"atone","26":"bagel","119":"batch","19":"delph","25":"nymph","127":"badly","1":"leben","28":"flied","2":"doing","31":"merer","7":"beefy","109":"queen","0":"colin","27":"hoing","3":"doing","30":"throb","81":"misos","126":"bacon","82":"plush","4":"prior","6":"could","33":"afoul","108":"gismo","5":"pound","23":"aback","21":"blind","102":"abacs","84":"dicks","32":"topic","111":"trout","29":"build","8":"abhor","83":"linum","48":"clipt","50":"cacti","85":"poses","112":"askew","86":"pouch","46":"lemon","34":"enemy","104":"erase","58":"abhor","55":"ethic","136":"ethos","56":"etude","52":"heart","54":"itchy","100":"leash","16":"opera","22":"abled","49":"react","129":"roast","171":"malva","175":"human","198":"adult","173":"salve","201":"satyr","200":"saute","174":"apron","180":"plink","182":"chump","207":"aloft","188":"bench","186":"lymph","164":"cling","190":"whelp","162":"plink","170":"pinch","168":"whoop","165":"bumph","189":"pinch","167":"beech","166":"newie","172":"adept","163":"whelp","195":"epoch","209":"skate","213":"smart","191":"blimp","169":"sperm","234":"plink","236":"gavel","237":"stair","242":"stare","240":"stark","226":"dimly","217":"abled","220":"steer","223":"stern","216":"knout","218":"knoll","224":"store","222":"amity","228":"amply","219":"strip","199":"sweat","128":"tease","110":"abhor","113":"terse","35":"there","87":"usurp"},"earnt":{"27":"clams","108":"spald","109":"skald","29":"flobs","36":"cibol","38":"croup","39":"bigos","45":"combi","37":"alist","110":"scalp","30":"snail","117":"beard","118":"trice","116":"abled","33":"splog","126":"agree","119":"glare","111":"kogal","114":"abide","28":"dotal","120":"algae","32":"angst","31":"tiara","46":"amply","48":"apron","123":"arena","115":"atone","57":"cymol","135":"sculp","54":"bigly","144":"palsy","153":"caper","75":"baron","136":"blush","55":"hilts","58":"ditto","81":"close","83":"sleep","84":"deice","87":"scope","101":"beret","99":"chuse","100":"agree","82":"thiol","0":"coils","2":"sigil","3":"coils","18":"locus","19":"booth","1":"pouch","6":"gulfs","90":"peise","8":"flush","9":"crios","11":"tours","105":"borne","42":"caged","96":"could","15":"pyoid","10":"mouls","12":"choir","17":"about","91":"tutor","26":"burnt","20":"about","137":"abled","66":"admin","60":"comfy","138":"loved","56":"cavil","74":"carat","72":"lymph","145":"chalk","35":"aisle","24":"corny","92":"music","63":"pyoid","62":"thigs","93":"sinew","5":"cloud","225":"eager","216":"eagle","234":"early","235":"earth","220":"eaten","226":"eater","168":"aback","191":"aback","164":"child","162":"clipe","180":"eerie","182":"egret","190":"elate","171":"abbey","165":"dovie","163":"aisle","189":"abase","194":"enact","192":"enema","175":"enter","198":"erase","173":"acorn","172":"ester","170":"event","199":"extra","44":"grant","102":"audio","86":"pulse","95":"inert","94":"abhor","13":"intro","4":"amnio","21":"moron","22":"north","85":"ditto","73":"adapt","69":"rainy","147":"amber","64":"actor","89":"scent","14":"snort","34":"askew","7":"gipsy","88":"stone","139":"taken","61":"tawny","127":"terra","40":"train","97":"trend","16":"trunk"},"ariel":{"162":"gypos","165":"doubt","168":"angst","189":"depot","183":"abase","169":"abled","198":"acrid","171":"donut","192":"about","163":"ymolt","210":"afire","164":"afoot","195":"abate","184":"alike","180":"agony","204":"aider","175":"aisle","190":"alarm","193":"alert","166":"aping","181":"alibi","187":"alien","196":"alter","170":"angel","173":"anvil","216":"borms","219":"abase","237":"arise","182":"axial","81":"canst","84":"scath","82":"clast","89":"bench","114":"tymps","115":"bilgy","83":"canst","111":"teach","108":"torcs","90":"canst","92":"favas","3":"sente","12":"tense","6":"smowt","21":"shunt","4":"close","13":"belle","33":"sowth","30":"suete","8":"notch","15":"dingy","9":"ponty","10":"pulmo","36":"gosht","85":"spate","112":"leafy","7":"pouts","19":"stung","1":"fouds","34":"devos","28":"courb","0":"musth","138":"diact","144":"debit","135":"stond","137":"batch","60":"ungod","153":"abate","75":"compt","72":"compt","78":"debar","65":"broil","57":"punto","54":"cunts","27":"horst","87":"notch","126":"chard","110":"corer","117":"tabid","18":"sowth","24":"adapt","20":"stack","99":"stept","45":"chest","42":"rinds","11":"curvy","91":"scand","31":"alarm","62":"cruel","100":"agony","86":"dempt","14":"devil","39":"terfs","74":"fudge","63":"adorn","56":"depot","55":"adapt","5":"whops","22":"glost","95":"email","113":"again","43":"delve","16":"binge","118":"flair","52":"flier","46":"flirt","109":"vapor","146":"afoot","2":"count","37":"abbey","93":"adage","17":"album","147":"irate","88":"laden","102":"admin","41":"peril","25":"plied","129":"raise","35":"above","48":"agape","40":"relic","119":"rival","51":"skier","26":"spiel","47":"angst","155":"trial"}}'
# <<<DATA_END>>>

# =============================================================================
#  WORD LISTS
# =============================================================================

ANSWERS = [] if _ANSWER_WORDS == "__BAKE_ME__" else _ANSWER_WORDS.split()
GUESSES = [] if _GUESS_WORDS == "__BAKE_ME__" else _GUESS_WORDS.split()

_GUESS_BYTES = [w.encode("ascii") for w in GUESSES]
_ANSWER_BYTES = [w.encode("ascii") for w in ANSWERS]
_GUESS_INDEX = {w: i for i, w in enumerate(GUESSES)}

try:
    OPENERS = json.loads(_OPENERS_TXT) if _OPENERS_TXT.strip() else {}
except Exception:
    OPENERS = {}
try:
    TURN2 = json.loads(_TURN2_TXT) if _TURN2_TXT.strip() else {}
except Exception:
    TURN2 = {}

# =============================================================================
#  PATTERN ENGINE
# =============================================================================

_GREEN = set("gG2\U0001f7e9")                  # green: g, G, 2, green square
_YELLOW = set("yY1\U0001f7e8")                 # yellow: y, Y, 1, yellow square
_GRAY = set("bBnNwW0\u2b1b\u2b1c\u25aa\u25a1")  # gray: b/n/w/0, black/white square

_PAT_CACHE = {}


def compute_pattern(g, a):
    """Feedback for guess g vs answer a (each a 5-byte word).

    Returns an int 0..242 whose base-3 digits are the per-position feedback,
    position 0 = most significant: 2 green, 1 yellow, 0 gray.
    Duplicate letters are handled exactly like the real game.
    """
    gr = 0
    if g[0] == a[0]:
        gr |= 1
    if g[1] == a[1]:
        gr |= 2
    if g[2] == a[2]:
        gr |= 4
    if g[3] == a[3]:
        gr |= 8
    if g[4] == a[4]:
        gr |= 16

    cnt = [0] * 26
    if not (gr & 1):
        cnt[a[0] - 97] += 1
    if not (gr & 2):
        cnt[a[1] - 97] += 1
    if not (gr & 4):
        cnt[a[2] - 97] += 1
    if not (gr & 8):
        cnt[a[3] - 97] += 1
    if not (gr & 16):
        cnt[a[4] - 97] += 1

    res = 0
    for i in range(5):
        if gr & (1 << i):
            res = res * 3 + 2
        elif cnt[g[i] - 97]:
            cnt[g[i] - 97] -= 1
            res = res * 3 + 1
        else:
            res = res * 3
    return res


def pat(gi, ai):
    """Cached pattern for guess index gi / answer index ai."""
    key = (gi, ai)
    v = _PAT_CACHE.get(key)
    if v is None:
        if len(_PAT_CACHE) >= 500_000:
            _PAT_CACHE.clear()
        v = compute_pattern(_GUESS_BYTES[gi], _ANSWER_BYTES[ai])
        _PAT_CACHE[key] = v
    return v


def pat_word(word, ai):
    """Cached pattern for an arbitrary (possibly non-dictionary) word."""
    key = (word, ai)
    v = _PAT_CACHE.get(key)
    if v is None:
        if len(_PAT_CACHE) >= 500_000:
            _PAT_CACHE.clear()
        v = compute_pattern(word.encode("ascii"), _ANSWER_BYTES[ai])
        _PAT_CACHE[key] = v
    return v


def ref_pattern(g, a):
    """Slow, obviously-correct reference used only for cross-checking."""
    g = [c - 97 for c in g]
    a = [c - 97 for c in a]
    res = [0] * 5
    used = [False] * 5
    for i in range(5):
        if g[i] == a[i]:
            res[i] = 2
            used[i] = True
    for i in range(5):
        if res[i]:
            continue
        for j in range(5):
            if not used[j] and g[i] == a[j]:
                res[i] = 1
                used[j] = True
                break
    return (((res[0] * 3 + res[1]) * 3 + res[2]) * 3 + res[3]) * 3 + res[4]


# =============================================================================
#  SCORING
# =============================================================================

def _log2(x):
    return math.log(x) / math.log(2)


# Empirically measured cost curve: E[guesses still needed | bucket of size c],
# fitted from full-dictionary sweeps, blended with the conservative recurrence
# (lambda = weight of the recurrence).  lambda=0.35 measured best over all
# 2309 answers: avg 3.577, worst 5 (pure empirical: 3.573 but worst 6).
_DEPTH_LAMBDA = 0.35
_DEPTH_ANCHORS = [[2, 2.0], [3, 2.0], [4, 2.0189], [5, 2.0], [6, 2.0893], [7, 2.1048],
                  [8, 2.1], [9, 2.2111], [10, 2.0818], [11, 2.303], [12, 2.2333],
                  [13, 2.3077], [14, 2.3571], [15, 2.2667], [16, 2.4125], [17, 2.3529],
                  [18, 2.5], [21, 2.5238], [22, 2.3485], [24, 2.25], [25, 2.42],
                  [26, 2.4615], [28, 2.6429], [30, 2.5333], [31, 2.5806], [33, 2.4848],
                  [35, 2.4857], [37, 2.5676], [41, 2.5366], [42, 2.881], [46, 2.6522],
                  [48, 2.7083], [55, 2.6909], [61, 2.7213], [64, 2.6719], [77, 2.7792],
                  [83, 2.7349], [108, 2.8056], [122, 2.9836], [126, 2.7937],
                  [147, 2.8639], [226, 3.0044]]
_ANCHOR_NS = [a[0] for a in _DEPTH_ANCHORS]
_ANCHOR_ES = [a[1] for a in _DEPTH_ANCHORS]
_DEPTH_REC = {}
_DEPTH_CACHE = {}


def _depth_rec(c):
    """Conservative recurrence: each guess splits c into ~3 parts."""
    if c <= 1:
        return 0.0
    v = _DEPTH_REC.get(c)
    if v is None:
        v = 1.0 + _depth_rec((c + 2) // 3)
        _DEPTH_REC[c] = v
    return v


def depth(c):
    """Approximate expected turns to finish a bucket of c candidates."""
    if c <= 1:
        return 0.0
    v = _DEPTH_CACHE.get(c)
    if v is not None:
        return v
    i = bisect.bisect_left(_ANCHOR_NS, c)
    if i == 0:
        e = _ANCHOR_ES[0]
    elif i >= len(_ANCHOR_NS):
        e = _ANCHOR_ES[-1]
    else:
        n0, n1 = _ANCHOR_NS[i - 1], _ANCHOR_NS[i]
        e = _ANCHOR_ES[i - 1] + (_ANCHOR_ES[i] - _ANCHOR_ES[i - 1]) * (c - n0) / float(n1 - n0)
    v = (1.0 - _DEPTH_LAMBDA) * e + _DEPTH_LAMBDA * _depth_rec(c)
    _DEPTH_CACHE[c] = v
    return v


def score_guess(gi, rem, getpat=pat):
    """(depth_score, expected_remaining, worst_bucket, entropy) for guess gi.

    depth_score = sum over feedback buckets of bucket_size * depth(bucket_size)
    and is the primary ranking criterion -- it is a direct proxy for the total
    number of guesses the game will still need.  Because a bucket of size 1
    contributes 0, guesses that could be the answer are naturally favoured."""
    n = len(rem)
    h = {}
    for ai in rem:
        p = getpat(gi, ai)
        h[p] = h.get(p, 0) + 1
    dsc = 0.0
    sq = 0
    mx = 0
    ent = 0.0
    inv = 1.0 / n
    for c in h.values():
        dsc += c * depth(c)
        sq += c * c
        if c > mx:
            mx = c
        pr = c * inv
        ent -= pr * _log2(pr)
    return dsc, sq * inv, mx, ent


def evaluate(gi, rem, getpat=pat):
    """(expected_remaining, worst_bucket, entropy) -- for display only."""
    n = len(rem)
    h = {}
    for ai in rem:
        p = getpat(gi, ai)
        h[p] = h.get(p, 0) + 1
    sq = 0
    mx = 0
    ent = 0.0
    inv = 1.0 / n
    for c in h.values():
        sq += c * c
        if c > mx:
            mx = c
        pr = c * inv
        ent -= pr * _log2(pr)
    return sq * inv, mx, ent


def choose_from(rem, getpat=pat, cands=None):
    """Best guess for answer set `rem`.

    * 1-2 answers left: guess one of them.
    * otherwise scan `cands` (default: the whole dictionary) and minimise the
      depth score; on an exact tie prefer a guess that could be the answer
      (it can win immediately).  Returns (word, (exp, mx, ent)).
    """
    n = len(rem)
    if n == 1:
        return ANSWERS[rem[0]], (1.0, 1, 0.0)
    if n == 2:
        return ANSWERS[rem[0]], (2.0, 1, 0.0)

    if cands is None:
        cands = range(len(GUESSES))
    n_ans = len(ANSWERS)

    best_key = None
    best_word = None
    ans_key = None
    ans_word = None

    for gi in cands:
        dsc, exp, mx, ent = score_guess(gi, rem, getpat)
        key = (dsc, exp, -ent)
        if best_key is None or key < best_key:
            best_key = key
            best_word = GUESSES[gi]
        if gi < n_ans and (ans_key is None or key < ans_key):
            ans_key = key
            ans_word = GUESSES[gi]

    if ans_word is not None and ans_key[0] <= best_key[0] + 1e-9:
        best_word = ans_word
    return best_word, evaluate(_GUESS_INDEX[best_word], rem, getpat)


def top_guesses(rem, k=5, getpat=pat, cands=None):
    """Top-k guesses as (word, exp, mx, ent, in_remaining).  The first entry is
    always the actual policy choice (see choose_from), so the suggestion and the
    hint table never disagree."""
    if cands is None:
        cands = range(len(GUESSES))
    remset = set(rem)
    rows = []
    for gi in cands:
        dsc, exp, mx, ent = score_guess(gi, rem, getpat)
        rows.append((dsc, exp, -ent, mx, gi))
    rows.sort()

    winner, _ = choose_from(rem, getpat, cands)
    gi_w = _GUESS_INDEX.get(winner)
    out = []
    added = set()
    if gi_w is not None:
        dsc, exp, mx, ent = score_guess(gi_w, rem, getpat)
        out.append((winner, exp, mx, ent, gi_w in remset))
        added.add(gi_w)
    for dsc, exp, neg, mx, gi in rows:
        if gi in added:
            continue
        out.append((GUESSES[gi], exp, mx, -neg, gi in remset))
        added.add(gi)
        if len(out) >= k:
            break
    return out


# =============================================================================
#  GAME STATE
# =============================================================================

class State(object):
    def __init__(self, hard=False):
        self.hard = hard
        self.rem = list(range(len(ANSWERS)))
        self.history = []      # list of (word, feedback_id)
        self.snapshots = []

    def possible_words(self):
        return [ANSWERS[i] for i in self.rem]

    def _pat_guess_answers(self, word, ai):
        gi = _GUESS_INDEX.get(word)
        if gi is None:
            return pat_word(word, ai)
        return pat(gi, ai)

    def apply(self, word, fb_id):
        self.snapshots.append((list(self.rem), list(self.history)))
        new = [ai for ai in self.rem if self._pat_guess_answers(word, ai) == fb_id]
        self.rem = new
        self.history.append((word, fb_id))

    def undo(self):
        if self.snapshots:
            self.rem, self.history = self.snapshots.pop()
            return True
        return False

    def is_consistent(self, word, fb_id):
        return any(self._pat_guess_answers(word, ai) == fb_id for ai in self.rem)

    def consistent_guesses(self):
        """Guesses consistent with every piece of feedback so far (Hard Mode)."""
        if not self.history:
            return list(range(len(GUESSES)))
        cands = []
        for gi in range(len(GUESSES)):
            gb = _GUESS_BYTES[gi]
            ok = True
            for word, fb in self.history:
                gi2 = _GUESS_INDEX.get(word)
                if gi2 is not None:
                    wb = _GUESS_BYTES[gi2]
                else:
                    wb = word.encode("ascii")
                if compute_pattern(gb, wb) != fb:
                    ok = False
                    break
            if ok:
                cands.append(gi)
        if not cands:
            # over-tight filter (e.g. repeated user guesses); fall back to all
            return list(range(len(GUESSES)))
        return cands


# =============================================================================
#  GUESS SELECTION (tables + fallback)
# =============================================================================

def pick(state, getpat=pat):
    """Best guess for the current state. Uses embedded tables when possible."""
    if not state.history and OPENERS:
        w = _OPENER if _OPENER in OPENERS else min(OPENERS, key=lambda x: OPENERS[x][0])
        dsc, exp, mx, ent = OPENERS[w]
        return w, (exp, mx, ent)
    if not state.hard and len(state.history) == 1 and TURN2:
        prev_word, prev_fb = state.history[0]
        tbl = TURN2.get(prev_word)
        if tbl:
            w = tbl.get(str(prev_fb))
            if w:
                exp, mx, ent = evaluate(_GUESS_INDEX[w], state.rem, getpat)
                return w, (exp, mx, ent)
    cands = None
    if state.hard:
        cands = state.consistent_guesses()
        if not cands:
            cands = list(range(len(GUESSES)))
    return choose_from(state.rem, getpat, cands)


def top_n(state, k=5):
    """Top-k suggestions (fast on turn 1 via embedded opener stats)."""
    if not state.history and OPENERS:
        rows = sorted(OPENERS.items(), key=lambda kv: kv[1][0])
        if _OPENER in OPENERS:
            rows = [(_OPENER, OPENERS[_OPENER])] + [r for r in rows if r[0] != _OPENER]
        out = []
        for w, (dsc, exp, mx, ent) in rows[:k]:
            out.append((w, exp, mx, ent, False))
        return out
    cands = None
    if state.hard:
        cands = state.consistent_guesses()
    return top_guesses(state.rem, k, pat, cands)


# =============================================================================
#  FEEDBACK PARSING / RENDERING
# =============================================================================

def parse_feedback(s):
    """Feedback string -> pattern id, or None if unreadable."""
    s = "".join(s.strip().split())
    codes = []
    for ch in s:
        if ch in _GREEN:
            codes.append(2)
        elif ch in _YELLOW:
            codes.append(1)
        elif ch in _GRAY:
            codes.append(0)
        else:
            return None
    if len(codes) != 5:
        return None
    return (((codes[0] * 3 + codes[1]) * 3 + codes[2]) * 3 + codes[3]) * 3 + codes[4]


def _digits(fb_id):
    d = fb_id
    pos = [0] * 5
    for i in range(4, -1, -1):
        pos[i] = d % 3
        d //= 3
    return pos


def feedback_emoji(fb_id):
    tiles = {0: "\u2b1b", 1: "\U0001f7e8", 2: "\U0001f7e9"}
    return "".join(tiles[c] for c in _digits(fb_id))


def render_tiles(word, fb_id):
    tiles = {2: "\033[42;30m", 1: "\033[43;30m", 0: "\033[100;30m"}
    out = []
    for ch, code in zip(word.upper(), _digits(fb_id)):
        out.append(tiles[code] + " %s \033[0m" % ch)
    return "".join(out)


# =============================================================================
#  CONSOLE HELPERS
# =============================================================================

_COLOR = True


def _enable_ansi():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleMode(ctypes.windll.kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


def _setup_io():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def c(text, code):
    return "\033[%sm%s\033[0m" % (code, text) if _COLOR else text


# =============================================================================
#  INTERACTIVE LOOP
# =============================================================================

def print_board(state):
    if not state.history:
        return
    print()
    for word, fb_id in state.history:
        if _COLOR:
            print("   " + render_tiles(word, fb_id))
        else:
            print("   %s  %s" % (word.upper(), feedback_emoji(fb_id)))
    print()


def _candidate_line(w, exp, mx, ent, in_ans):
    extra = "   <- could be the answer" if in_ans else ""
    return "%s  exp %6.1f  worst %3d  info %4.2f bits%s" % (w.upper(), exp, mx, ent, extra)


def hint(state):
    rem = state.rem
    n = len(rem)
    print("   %d candidate%s remaining" % (n, "" if n == 1 else "s"))
    if n <= 15:
        print("   -> " + ", ".join(w.upper() for w in state.possible_words()))
        print()
    rows = top_n(state)
    print("   Top guesses:")
    for i, (w, exp, mx, ent, in_ans) in enumerate(rows, 1):
        print("     %d. %s" % (i, _candidate_line(w, exp, mx, ent, in_ans)))


def recommend_line(state):
    word, (exp, mx, ent) = pick(state)
    return "   Best guess: %s   (expects %.0f candidate%s left, worst %d)" % (
        c(word.upper(), "1;36"), exp, "" if exp == 1 else "s", mx)


def simulate_game(target, hard=False):
    """Preview the solver's own line for a given answer word."""
    if target not in GUESSES and target not in ANSWERS:
        print("   note: '%s' is not a known word; simulating anyway." % target)
    tbytes = target.encode("ascii")
    st = State(hard=hard)
    print("   --- simulating %s ---" % target.upper())
    while True:
        if len(st.rem) == 1:
            print("   solved %s in %d guess%s." % (
                c(ANSWERS[st.rem[0]].upper(), "1;32"),
                len(st.history), "" if len(st.history) == 1 else "es"))
            return
        word, _ = pick(st)
        fb = compute_pattern(word.encode("ascii"), tbytes)
        st.apply(word, fb)
        print_board(st)
        if len(st.rem) == 0:
            print("   no candidates remain (target not in the official answer list, or feedback inconsistent).")
            return


# =============================================================================
#  GRAPHICAL INTERFACE  (--gui)
# =============================================================================

def run_gui(root=None):
    """Wordle board GUI. Click tiles to cycle gray -> yellow -> green."""
    try:
        import tkinter as tk
    except Exception:
        print("Error: tkinter is not available; use the console interface instead.")
        return None
    if not GUESSES:
        print("Error: word data missing. Run with --bake first.")
        return None

    BG = "#121213"
    BORDER = "#3a3a3c"
    BORDER_ACTIVE = "#565758"
    C_GRAY, C_YEL, C_GRN = "#787c7e", "#c9b458", "#6aaa64"
    FG, FG_DIM = "#ffffff", "#9a9b9e"
    KEY_BG = "#818384"
    PANEL = "#1c1c1f"
    BTN_BG, BTN_HI = "#333339", "#4a4a52"

    WIN_FB = 242                       # all-green feedback id

    class App(object):
        def __init__(self, master):
            self.root = master
            self.state = State(hard=False)
            self.buf = []
            self.colors = [0] * 5
            self.won = False
            self.lost = False
            self.daily = False
            self.stats = load_stats()
            self._stats_undo = None
            self._build()
            self.refresh()
            self.set_status("Type or click a suggested guess, click its tiles to match "
                            "Wordle's colours, then press ENTER.")

        # ---------- layout ----------

        def _build(self):
            r = self.root
            r.title("Wordle Solver")
            r.configure(bg=BG)
            r.minsize(920, 690)

            head = tk.Frame(r, bg=BG)
            head.pack(fill="x", padx=18, pady=(12, 2))
            tk.Label(head, text="W O R D L E   S O L V E R", bg=BG, fg=FG,
                     font=("Segoe UI", 17, "bold")).pack(side="left")
            tk.Label(head, text="official NYT dictionary: %d answers / %d guesses"
                     % (len(ANSWERS), len(GUESSES)), bg=BG, fg=FG_DIM,
                     font=("Segoe UI", 10)).pack(side="right")

            body = tk.Frame(r, bg=BG)
            body.pack(fill="both", expand=True, padx=14, pady=6)

            left = tk.Frame(body, bg=BG)
            left.pack(side="left", fill="both", expand=True)

            board = tk.Frame(left, bg=BG)
            board.pack(pady=(8, 2))
            self.tiles = []
            for row in range(6):
                cells = []
                for col in range(5):
                    lbl = tk.Label(board, text="", width=3, bg=BG, fg=FG,
                                   font=("Consolas", 24, "bold"),
                                   highlightthickness=2,
                                   highlightbackground=BORDER, highlightcolor=BORDER)
                    lbl.grid(row=row, column=col, padx=3, pady=3, ipadx=6, ipady=6)
                    lbl.bind("<Button-1>", lambda e, rr=row, cc=col: self._tile_click(rr, cc))
                    lbl.bind("<Button-3>", lambda e, rr=row, cc=col: self._tile_click(rr, cc, back=True))
                    cells.append(lbl)
                self.tiles.append(cells)

            self.status = tk.Label(left, text="", bg=BG, fg=FG_DIM, wraplength=520,
                                   justify="left", font=("Segoe UI", 10))
            self.status.pack(fill="x", pady=(8, 0))

            self.keys = {}
            kb = tk.Frame(left, bg=BG)
            kb.pack(pady=(10, 4))
            rows = [("q", "w", "e", "r", "t", "y", "u", "i", "o", "p"),
                    ("a", "s", "d", "f", "g", "h", "j", "k", "l"),
                    ("ENTER", "z", "x", "c", "v", "b", "n", "m", "BACK")]
            for kr, keys in enumerate(rows):
                line = tk.Frame(kb, bg=BG)
                line.grid(row=kr, column=0, columnspan=12, pady=3)
                for k in keys:
                    wide = k in ("ENTER", "BACK")
                    lbl = tk.Label(line, text=k if wide else k.upper(),
                                   width=7 if wide else 3, bg=KEY_BG, fg=FG,
                                   font=("Segoe UI", 11, "bold"), pady=5, cursor="hand2")
                    lbl.pack(side="left", padx=3)
                    lbl.bind("<Button-1>", lambda e, kk=k: self._key_press(kk))
                    if not wide:
                        self.keys[k] = lbl

            right = tk.Frame(body, bg=PANEL, width=330)
            right.pack(side="right", fill="y", padx=(12, 0))
            right.pack_propagate(False)

            def section(txt):
                return tk.Label(right, text=txt, bg=PANEL, fg=FG_DIM,
                                font=("Segoe UI", 9, "bold"))

            tk.Frame(right, bg=PANEL).pack(pady=6)
            section("SUGGESTED GUESS").pack(anchor="w", padx=14)
            self.best_word = tk.Label(right, text="-", bg=PANEL, fg=C_GRN,
                                      font=("Segoe UI", 26, "bold"), cursor="hand2")
            self.best_word.pack(anchor="w", padx=14)
            self.best_word.bind("<Button-1>", lambda e: self._alt_click(0))
            self.best_stats = tk.Label(right, text="", bg=PANEL, fg=FG_DIM,
                                       font=("Segoe UI", 10))
            self.best_stats.pack(anchor="w", padx=14, pady=(0, 8))

            section("ALTERNATIVES   (* could be the answer)").pack(anchor="w", padx=14)
            self.alt_labels = []
            for i in range(5):
                lbl = tk.Label(right, text="-", bg=PANEL, fg=FG, anchor="w",
                               font=("Consolas", 12), cursor="hand2")
                lbl.pack(fill="x", padx=14, pady=1)
                lbl.bind("<Button-1>", lambda e, ii=i: self._alt_click(ii))
                self.alt_labels.append(lbl)

            tk.Frame(right, bg=PANEL).pack(pady=6)
            self.cand_count = tk.Label(right, text="", bg=PANEL, fg=FG_DIM,
                                       font=("Segoe UI", 10))
            self.cand_count.pack(anchor="w", padx=14)

            lister = tk.Frame(right, bg=PANEL)
            lister.pack(fill="both", expand=True, padx=14, pady=(4, 4))
            sb = tk.Scrollbar(lister)
            sb.pack(side="right", fill="y")
            self.cand_list = tk.Listbox(lister, bg="#141416", fg=FG, height=9,
                                        font=("Consolas", 11), relief="flat",
                                        highlightthickness=0, selectbackground=C_GRN,
                                        selectforeground="#101010", yscrollcommand=sb.set,
                                        exportselection=False)
            self.cand_list.pack(side="left", fill="both", expand=True)
            sb.config(command=self.cand_list.yview)
            self.cand_list.bind("<ButtonRelease-1>", lambda e: self._list_click())

            ctl = tk.Frame(right, bg=PANEL)
            ctl.pack(fill="x", padx=14, pady=(2, 0))
            self.hard_var = tk.BooleanVar(value=False)
            self.hard_chk = tk.Checkbutton(ctl, text="Hard mode", variable=self.hard_var,
                                           command=self._toggle_hard, bg=PANEL, fg=FG,
                                           activebackground=PANEL, activeforeground=FG,
                                           selectcolor="#101010",
                                           font=("Segoe UI", 10))
            self.hard_chk.pack(side="left")
            self.stats_lbl = tk.Label(ctl, text="", bg=PANEL, fg=FG_DIM,
                                      font=("Segoe UI", 9, "bold"))
            self.stats_lbl.pack(side="right")

            ctl2 = tk.Frame(right, bg=PANEL)
            ctl2.pack(fill="x", padx=14, pady=(6, 10))

            def btn(txt, fn):
                return tk.Button(ctl2, text=txt, command=fn,
                                 bg=BTN_BG, fg=FG, relief="flat", padx=8, pady=3,
                                 activebackground=BTN_HI, activeforeground=FG,
                                 cursor="hand2", font=("Segoe UI", 9))

            self.undo_btn = btn("Undo", self._undo)
            self.undo_btn.pack(side="left")
            btn("Share", self._share).pack(side="left", padx=(6, 0))
            btn("Daily", self._daily_game).pack(side="right")
            btn("Random", self._new_game).pack(side="right", padx=(0, 6))

            for seq, fn in (("<Key>", self._on_key),):
                r.bind(seq, fn)

        # ---------- helpers ----------

        def set_status(self, msg, err=False, win=False):
            color = FG_DIM
            if err:
                color = "#e6b84a"
            if win:
                color = C_GRN
            self.status.configure(text=msg, fg=color)

        def _paint_tile(self, lbl, ch, code):
            if ch is None:
                lbl.configure(text="", bg=BG, fg=FG,
                              highlightbackground=BORDER, highlightcolor=BORDER)
            else:
                bgmap = {-1: "#3f4143", 0: C_GRAY, 1: C_YEL, 2: C_GRN}
                bg = bgmap.get(code, BG)
                hl = BORDER_ACTIVE if code == -1 and self._is_active_row() else bg
                lbl.configure(text=" " + ch.upper() + " ", bg=bg, fg="#ffffff",
                              highlightbackground=hl, highlightcolor=hl)

        def _is_active_row(self):
            return len(self.state.history) < 6

        def _busy(self):
            return self.won or self.lost

        # ---------- rendering ----------

        def refresh(self):
            hist = self.state.history
            for row in range(6):
                cells = self.tiles[row]
                if row < len(hist):
                    word, fb = hist[row]
                    ds = _digits(fb)
                    for i in range(5):
                        self._paint_tile(cells[i], word[i], ds[i])
                elif row == len(hist) and not self._busy():
                    for i in range(5):
                        if i < len(self.buf):
                            self._paint_tile(cells[i], self.buf[i], self.colors[i])
                        else:
                            self._paint_tile(cells[i], None, -1)
                else:
                    for i in range(5):
                        self._paint_tile(cells[i], None, -1)
            self._recolor_keys()
            self._update_panel()
            self.undo_btn.configure(state="normal" if self.state.snapshots else "disabled")
            self.hard_chk.configure(state="disabled" if hist else "normal")
            self._refresh_stats_label()

        def _refresh_stats_label(self):
            s = self.stats
            self.stats_lbl.configure(text="streak %d  best %d  W%d-L%d"
                                     % (s["streak"], s["best"], s["wins"], s["losses"]))

        def _recolor_keys(self):
            rank = {ch: 0 for ch in self.keys}
            order = {0: 1, 1: 2, 2: 3}
            for word, fb in self.state.history:
                for ch, dcode in zip(word, _digits(fb)):
                    rank[ch] = max(rank.get(ch, 0), order[dcode])
            bgmap = {0: KEY_BG, 1: C_GRAY, 2: C_YEL, 3: C_GRN}
            for ch, lbl in self.keys.items():
                lbl.configure(bg=bgmap[rank[ch]])

        def _update_panel(self):
            st = self.state
            n = len(st.rem)
            self.cand_list.delete(0, "end")
            if n == 0:
                self.cand_count.configure(text="no candidates remain")
                self.best_word.configure(text="?")
                self.best_stats.configure(text="")
                for l in self.alt_labels:
                    l.configure(text="-")
                return
            words = st.possible_words()
            self.cand_count.configure(text="%d candidate%s remaining"
                                      % (n, "" if n == 1 else "s"))
            if n <= 400:
                for wd in sorted(words):
                    self.cand_list.insert("end", wd.upper())
            else:
                self.cand_list.insert("end", "(%d words - too many to list)" % n)
            if self.won:
                ans = ANSWERS[st.rem[0]].upper() if n == 1 else "?"
                self.best_word.configure(text=ans)
                self.best_stats.configure(text="solved in %d guess%s"
                                          % (len(st.history),
                                             "" if len(st.history) == 1 else "es"))
                for l in self.alt_labels:
                    l.configure(text="-")
                return
            self.root.update_idletasks()
            word, (exp, mx, ent) = pick(st)
            rows = top_n(st, 5)
            self.alt_rows = rows
            shown_best = False
            for i, (wd, e2, m2, e3, in_ans) in enumerate(rows):
                mark = " *" if in_ans else ""
                tag = "  <- best" if wd == word else ""
                self.alt_labels[i].configure(
                    text="%-5s  exp %5.1f  worst %3d%s%s" % (wd.upper(), e2, m2, mark, tag))
                if wd == word:
                    shown_best = True
            if not shown_best:
                for i in range(len(rows) - 1):
                    self.alt_labels[i + 1].configure(text=self.alt_labels[i].cget("text"))
                self.alt_labels[0].configure(
                    text="%-5s  exp %5.1f  worst %3d  <- best" % (word.upper(), exp, mx))
            self.best_word.configure(text=word.upper())
            if n == 1:
                self.best_stats.configure(text="the answer!")
            else:
                self.best_stats.configure(text="expects ~%.0f candidates left   worst bucket %d"
                                          % (exp, mx))

        # ---------- input ----------

        def _tile_click(self, row, col, back=False):
            if self._busy() or row != len(self.state.history) or col >= len(self.buf):
                return
            step = -1 if back else 1
            self.colors[col] = (self.colors[col] + step) % 3
            self._paint_tile(self.tiles[row][col], self.buf[col], self.colors[col])

        def _type_letter(self, ch):
            if self._busy() or len(self.buf) >= 5:
                return
            self.buf.append(ch)
            self.colors[len(self.buf) - 1] = 0
            row = len(self.state.history)
            self._paint_tile(self.tiles[row][len(self.buf) - 1], ch, 0)

        def _backspace(self):
            if self._busy() or not self.buf:
                return
            self.buf.pop()
            row = len(self.state.history)
            pos = len(self.buf)
            self._paint_tile(self.tiles[row][pos], None, -1)

        def _clear_row(self):
            while self.buf:
                self._backspace()

        def _key_press(self, k):
            if k == "ENTER":
                self._submit()
            elif k == "BACK":
                self._backspace()
            else:
                self._type_letter(k)

        def _on_key(self, ev):
            if ev.keysym == "Return":
                self._submit()
            elif ev.keysym == "BackSpace":
                self._backspace()
            elif ev.keysym == "Escape":
                self._clear_row()
            elif ev.char and len(ev.char) == 1 and ev.char.isalpha():
                self._type_letter(ev.char.lower())

        def _fill_word(self, word):
            if self._busy():
                return
            self._clear_row()
            for ch in word.lower():
                self._type_letter(ch)

        def _alt_click(self, i):
            if getattr(self, "alt_rows", None) and i < len(self.alt_rows):
                self._fill_word(self.alt_rows[i][0])

        def _list_click(self):
            sel = self.cand_list.curselection()
            if not sel:
                return
            txt = self.cand_list.get(sel[0]).strip().lower()
            if len(txt) == 5 and txt.isalpha():
                self._fill_word(txt)

        def _toggle_hard(self):
            if self.state.history:
                self.hard_var.set(not self.hard_var.get())
                self.set_status("Finish or restart the game to change hard mode.", err=True)
                return
            self.state = State(hard=self.hard_var.get())
            self.refresh()

        def _new_game(self):
            self.state = State(hard=self.hard_var.get())
            self.buf = []
            self.colors = [0] * 5
            self.won = False
            self.lost = False
            self.daily = False
            self._stats_undo = None
            self.refresh()
            self.set_status("New game.")

        def _daily_game(self):
            self._new_game()
            self.daily = True
            wd = daily_word().upper()
            already = self.stats.get("last_daily") == date.today().isoformat()
            note = " - today's puzzle already counted" if already else ""
            self.set_status("Daily puzzle for %s%s." % (date.today().isoformat(), note))

        def _record_result(self, win):
            import copy
            self._stats_undo = copy.deepcopy(self.stats)
            s = self.stats
            today = date.today().isoformat()
            if self.daily and s.get("last_daily") == today:
                return False
            if win:
                s["wins"] += 1
                s["streak"] += 1
                s["best"] = max(s.get("best", 0), s["streak"])
                row = min(6, max(1, len(self.state.history)))
                s.setdefault("dist", [0] * 7)[row] += 1
            else:
                s["losses"] += 1
                s["streak"] = 0
            if self.daily:
                s["last_daily"] = today
            save_stats(s)
            return True

        def _share(self):
            hist = self.state.history
            if not hist:
                self.set_status("Nothing to share yet.", err=True)
                return
            tiles = {0: "\u2b1b", 1: "\U0001f7e8", 2: "\U0001f7e9"}
            head = "Wordle Solver %s/6%s" % (
                "X" if self.lost else len(hist), "*" if self.state.hard else "")
            lines = [head]
            for word, fb in hist:
                lines.append("".join(tiles[cd] for cd in _digits(fb)))
            text = "\n".join(lines)
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(text)
                self.root.update()
                self.set_status("Result copied to clipboard.")
            except Exception:
                self.set_status("Clipboard unavailable.", err=True)

        def _animate_win(self):
            row = len(self.state.history) - 1
            cells = self.tiles[row]

            def flash(step):
                for lbl in cells:
                    try:
                        lbl.configure(bg="#86c783" if step % 2 == 0 else C_GRN)
                    except Exception:
                        return
                if step < 5:
                    self.root.after(140, lambda: flash(step + 1))
                else:
                    for lbl in cells:
                        try:
                            lbl.configure(bg=C_GRN)
                        except Exception:
                            pass

            flash(0)

        def _undo(self):
            if not self.state.undo():
                self.set_status("Nothing to undo.", err=True)
                return
            if (self.won or self.lost) and self._stats_undo is not None:
                self.stats = self._stats_undo
                save_stats(self.stats)
            self._stats_undo = None
            self.buf = []
            self.colors = [0] * 5
            self.won = False
            self.lost = False
            self.refresh()

        # ---------- submit ----------

        def _submit(self):
            if self._busy():
                return
            if len(self.buf) != 5:
                self.set_status("Need 5 letters before submitting.", err=True)
                return
            word = "".join(self.buf)
            fb = 0
            for cd in self.colors:
                fb = fb * 3 + cd
            if word not in _GUESS_INDEX:
                note = "note: '%s' is not in the official guess list; counted anyway." % word
            else:
                note = None
            if not self.state.is_consistent(word, fb):
                self.set_status("Those colours rule out every candidate - one tile is wrong. "
                                "Click the tiles again, press Escape to clear, or Undo.",
                                err=True)
                return
            self.state.apply(word, fb)
            self.buf = []
            self.colors = [0] * 5
            n = len(self.state.rem)
            if fb == WIN_FB:
                self.won = True
                self._record_result(True)
                self.refresh()
                self._animate_win()
                self.set_status("Solved in %d guess%s!  Share copies the emoji grid."
                                % (len(self.state.history),
                                   "" if len(self.state.history) == 1 else "es"), win=True)
                return
            if n == 0:
                self.lost = True
                self._record_result(False)
                self.refresh()
                self.set_status("Inconsistent - no candidates remain. Use Undo.", err=True)
                return
            if len(self.state.history) >= 6:
                self.lost = True
                recorded = self._record_result(False)
                reveal = ANSWERS[self.state.rem[0]].upper() if n == 1 else \
                    "(%d candidates left - no unique answer)" % n
                self.refresh()
                self.set_status("Out of rows - it was %s. Undo to retry." % reveal, err=True)
                return
            self.refresh()
            if n == 1:
                self.set_status("Only one candidate left: play it! (%s)"
                                % ANSWERS[self.state.rem[0]].upper(), win=True)
            elif note:
                self.set_status(note)
            else:
                self.set_status("%d candidates left - suggestion updated." % n)

    app = App(root if root is not None else tk.Tk())
    if root is None:
        app.root.mainloop()
    return app


def main():
    global _COLOR
    args = sys.argv[1:]

    if not args or "--gui" in args or "-g" in args:
        run_gui()
        return

    if "--cli" in args or "-c" in args:
        args = [a for a in args if a not in ("--cli", "-c")]

    if "--bake" in args:
        _setup_io()
        if "--rebake" in args:
            run_rebake()
        else:
            run_bake()
        return
    if "--benchmark" in args:
        _setup_io()
        _COLOR = "--no-color" not in args
        n = 50
        for i, a in enumerate(args):
            if a == "--benchmark" and i + 1 < len(args) and args[i + 1].lstrip("-").isdigit():
                n = int(args[i + 1])
        run_benchmark(n)
        return
    if "--no-color" in args:
        _COLOR = False
    hard = "--hard" in args

    _enable_ansi()
    _setup_io()

    if not GUESSES:
        print("Error: word data missing. Run with --bake first.")
        return

    state = State(hard=hard)

    print()
    print(c("   =====  W O R D L E   S O L V E R  =====", "1;36"))
    print("   official NYT dictionary: %d answers / %d guesses" % (len(ANSWERS), len(GUESSES)))
    if hard:
        print("   hard mode ON")
    print()
    print(recommend_line(state))
    print()
    print("   For each guess type:  <word> <feedback>     e.g.   raise yggbb")
    print("   Commands: hint | list | undo | new | simulate <word> | quit")
    print()

    while True:
        try:
            raw = input(c("   > ", "1;36")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n   bye!")
            return
        if not raw:
            continue
        low = raw.lower()
        if low in ("quit", "exit", "q", "bye"):
            print("   bye!")
            return
        if low in ("hint", "?"):
            hint(state)
            continue
        if low in ("list", "l"):
            words = state.possible_words()
            if len(words) <= 40:
                print("   -> " + ", ".join(w.upper() for w in words))
            else:
                print("   %d candidates; try 'hint'" % len(words))
            continue
        if low in ("undo", "back"):
            if state.undo():
                print("   reverted.")
                print(recommend_line(state))
            else:
                print("   nothing to undo.")
            continue
        if low in ("new", "reset"):
            state = State(hard=hard)
            print("   new game.")
            print(recommend_line(state))
            continue
        if low.startswith("simulate") or low.startswith("sim "):
            rest = raw.split(None, 1)
            target = rest[1].lower() if len(rest) > 1 else None
            if target is None or not (len(target) == 5 and target.isalpha()):
                print("   usage: simulate <word>")
                continue
            simulate_game(target, hard=hard)
            continue

        parts = raw.split()
        word = parts[0].lower()
        if not (len(word) == 5 and word.isalpha()):
            print("   I need a 5-letter word.")
            continue
        if word not in _GUESS_INDEX:
            print("   note: '%s' is not in the official guess list (continuing anyway)." % word)

        if len(parts) >= 2:
            fb_id = parse_feedback(parts[1])
            if fb_id is None:
                print("   couldn't read that feedback; use e.g. gyygg, 12000 or paste the tiles.")
                continue
        else:
            fb = input("   feedback (g/y/b or paste tiles): ").strip()
            fb_id = parse_feedback(fb)
            if fb_id is None:
                print("   couldn't read that feedback.")
                continue

        if not state.is_consistent(word, fb_id):
            print("   warning: that feedback leaves zero candidates (typo?). Type 'undo' and re-enter.")
            continue

        state.apply(word, fb_id)
        print_board(state)

        if len(state.rem) == 1:
            print("   Solved! The word is  %s  in %d guess%s." % (
                c(ANSWERS[state.rem[0]].upper(), "1;32"),
                len(state.history), "" if len(state.history) == 1 else "es"))
            again = input(c("   Play again? (y/n) ", "1;36")).strip().lower()
            if again and again[0] == "y":
                state = State(hard=hard)
                print(recommend_line(state))
            else:
                return
        elif len(state.rem) == 0:
            print("   no candidates remain; type 'undo' to fix the feedback.")
        else:
            print(recommend_line(state))


# =============================================================================
#  BENCHMARK
# =============================================================================

def run_benchmark(n):
    print("Building pattern matrix (%d x %d) ..." % (len(GUESSES), len(ANSWERS)))
    t0 = time.time()
    M = []
    for gb in _GUESS_BYTES:
        row = bytearray(len(ANSWERS))
        for ai, ab in enumerate(_ANSWER_BYTES):
            row[ai] = compute_pattern(gb, ab)
        M.append(row)
    print("   built in %.1fs" % (time.time() - t0))

    def gp(gi, ai):
        return M[gi][ai]

    random.seed(2026)
    sample = random.sample(range(len(ANSWERS)), min(n, len(ANSWERS)))

    total = 0
    solved = 0
    dist = {}
    t0 = time.time()
    for k, ai in enumerate(sample):
        st = State()
        turns = 0
        while True:
            turns += 1
            if len(st.rem) == 1:
                break
            word, _ = pick(st, gp)
            gi = _GUESS_INDEX[word]
            fb = gp(gi, ai)
            st.rem = [a for a in st.rem if gp(gi, a) == fb]
            st.history.append((word, fb))
            if not st.rem:
                break
        if len(st.rem) == 1 and st.rem[0] == ai:
            solved += 1
        total += turns
        dist[turns] = dist.get(turns, 0) + 1
        if (k + 1) % 10 == 0 or k + 1 == len(sample):
            print("   %d/%d games ... avg %.3f" % (k + 1, len(sample), total / (k + 1)))

    print()
    print("   Games:        %d" % len(sample))
    print("   Solved:       %d (%.0f%%)" % (solved, 100.0 * solved / len(sample)))
    print("   Average:      %.3f guesses" % (total / len(sample)))
    print("   Distribution: %s" % ", ".join("G%d:%d" % (g, cc) for g, cc in sorted(dist.items())))


# =============================================================================
#  BAKE  (developer)
# =============================================================================

def run_rebake():
    """Re-embed existing computed data into the current source (fast)."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "wordle_solver.py"), encoding="utf-8").read()
    old = open(os.path.join(here, "wordle_solver_baked.py"), encoding="utf-8").read()
    data = old.partition("# <<<DATA_START>>>")[2].partition("# <<<DATA_END>>>")[0]
    head = src.partition("# <<<DATA_START>>>")[0]
    tail = src.partition("# <<<DATA_END>>>")[2]
    new = head + "# <<<DATA_START>>>" + data + "# <<<DATA_END>>>" + tail
    ast_ok(new)
    out = os.path.join(here, "wordle_solver_baked.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(new)
    print("re-baked from existing data -> %s" % out)


def ast_ok(text):
    import ast as _ast
    _ast.parse(text)


def run_bake():
    global ANSWERS, GUESSES, _GUESS_BYTES, _ANSWER_BYTES, _GUESS_INDEX, OPENERS, TURN2

    here = os.path.dirname(os.path.abspath(__file__))
    answers_file = os.path.join(here, "answers_clean.txt")
    guesses_file = os.path.join(here, "guesses_clean.txt")
    if not (os.path.exists(answers_file) and os.path.exists(guesses_file)):
        print("need answers_clean.txt and guesses_clean.txt next to the script.")
        return

    answers = [w for w in open(answers_file, encoding="utf-8").read().split() if w]
    nonsol = [w for w in open(guesses_file, encoding="utf-8").read().split() if w]
    guesses = answers + nonsol
    assert len(answers) == 2309, len(answers)
    assert len(guesses) == len(set(guesses)), "duplicate words"

    ANSWERS = answers
    GUESSES = guesses
    _GUESS_BYTES = [w.encode("ascii") for w in guesses]
    _ANSWER_BYTES = [w.encode("ascii") for w in answers]
    _GUESS_INDEX = {w: i for i, w in enumerate(guesses)}

    print("Computing pattern matrix (%d x %d) ..." % (len(guesses), len(answers)))
    t0 = time.time()
    M = []
    for gb in _GUESS_BYTES:
        row = bytearray(len(answers))
        for ai, ab in enumerate(_ANSWER_BYTES):
            row[ai] = compute_pattern(gb, ab)
        M.append(row)
    print("   matrix in %.1fs" % (time.time() - t0))

    getpat = lambda g, a: M[g][a]

    all_rem = list(range(len(answers)))
    scored = []
    for gi in range(len(guesses)):
        dsc, exp, mx, ent = score_guess(gi, all_rem, getpat)
        scored.append((dsc, exp, -ent, mx, gi))
    scored.sort()
    openers = {}
    print("   Top openers:")
    for rank, (dsc, exp, neg, mx, gi) in enumerate(scored[:12], 1):
        ent = -neg
        openers[guesses[gi]] = [round(dsc, 1), round(exp, 2), mx, round(ent, 3)]
        print("     %2d. %s   exp %.2f   worst %d   info %.2f   dsc %.0f" % (rank, guesses[gi].upper(), exp, mx, ent, dsc))

    turn2 = {}
    for rank, (dsc, exp, neg, mx, gi) in enumerate(scored[:25], 1):
        opener = guesses[gi]
        groups = {}
        for ai in range(len(answers)):
            groups.setdefault(M[gi][ai], []).append(ai)
        tbl = {}
        t1 = time.time()
        for p, group in groups.items():
            w, _ = choose_from(group, getpat)
            tbl[str(p)] = w
        turn2[opener] = tbl
        print("   turn-2 table for %-6s : %d patterns (%.1fs)" % (opener.upper(), len(tbl), time.time() - t1))

    OPENERS = openers
    TURN2 = turn2

    src = open(os.path.join(here, "wordle_solver.py"), encoding="utf-8").read()
    if "# <<<DATA_START>>>" not in src or "# <<<DATA_END>>>" not in src:
        print("error: data markers not found in source.")
        return
    head = src.partition("# <<<DATA_START>>>")[0]
    tail = src.partition("# <<<DATA_END>>>")[2]
    block = (
        "# <<<DATA_START>>>\n"
        "_ANSWER_WORDS = %r\n" % " ".join(answers)
        + "_GUESS_WORDS = %r\n" % " ".join(guesses)
        + "_OPENERS_TXT = %r\n" % json.dumps(openers, separators=(",", ":"))
        + "_TURN2_TXT = %r\n" % json.dumps(turn2, separators=(",", ":"))
        + "# <<<DATA_END>>>"
    )
    new = head + block + tail

    out = os.path.join(here, "wordle_solver_baked.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(new)
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
