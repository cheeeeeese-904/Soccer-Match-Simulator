"""Smoke test: build two teams and run a full match end to end."""

from football_sim.world.squads import make_team
from football_sim.core.engine import Match
from football_sim.core.match_state import MatchContext

if __name__ == "__main__":
    home = make_team("Rapid Wien", star=0.68, style="gegenpress", seed=11)
    away = make_team("Sturm Graz", star=0.72, style="possession", seed=22)

    ctx = MatchContext(competition="Test Cup", importance=0.8,
                       is_knockout=True, tournament_rule="penalties")

    m = Match(home, away, context=ctx, seed=837492, debug=False)
    st = m.simulate(validate=True, finalize=True)

    print(f"FT {home.name} {st.score[0]} - {st.score[1]} {away.name}")
    print(f"Possession {st.possession_percentage()[0]:.0f}-{st.possession_percentage()[1]:.0f}")
    print(f"Shots {st.shots}  |  SOT {st.shots_on_target}  |  xG {st.xg[0]:.2f}-{st.xg[1]:.2f}")
    print(f"Corners {st.corners}  |  Fouls {st.fouls}  |  Yellows {st.yellows}  |  Reds {st.reds}")
    print(f"Offsides {st.offsides}  |  Saves {st.saves}")
    if st.shootout_score is not None:
        print(f"Shootout {st.shootout_score}")
    print(f"Winner: {['home', 'away'][st.winner] if st.winner is not None else 'none'}")
    print(f"Events: {len(st.events.events())}")