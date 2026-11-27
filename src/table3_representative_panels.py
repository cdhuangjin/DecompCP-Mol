"""Build compact, paired main- and mixed-stream Table 3 panels for completed ten-seed blocks."""
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "tables"
REPRESENTATIVE = ["Lipophilicity.csv", "BBBP.csv", "herg.csv"]


def main():
    outcomes = pd.read_csv(TABLES / "table3-per-seed.csv")
    outcomes = outcomes[(outcomes.method == "DecompCP-Mol") & outcomes.dataset.isin(REPRESENTATIVE)]
    routes = pd.read_csv(TABLES / "mixed-route-outcomes-per-seed.csv").rename(columns={"model": "base"})
    keys = ["dataset", "base", "budget", "seed"]
    rates = routes.pivot(index=keys, columns=["scaffold", "route"], values="route_fraction")
    rates.columns = ["mixed_" + scaffold + "_" + route for scaffold, route in rates.columns]
    measured = ["fixed_purity", "fixed_recall", "quartile_purity", "quartile_recall",
                "mean_rejected_structural_novelty", "score_novelty_spearman", "aurc", "retained_rmse", "retained_auroc"]
    primary = outcomes[outcomes.protocol == "scaffold_new"].set_index(keys)[measured].add_prefix("primary_")
    mixed = outcomes[outcomes.protocol == "mixed"].set_index(keys)[["novelty_share_new"]]
    mixed = mixed.rename(columns={"novelty_share_new": "mixed_new_share_among_referrals"})
    joined = primary.join(mixed, how="inner", validate="one_to_one").join(rates, how="inner", validate="one_to_one")
    for scaffold in ("known", "new"):
        columns = [f"mixed_{scaffold}_{route}" for route in ("accept", "cliff_review", "novelty_abstain")]
        np.testing.assert_allclose(joined[columns].sum(axis=1,skipna=False), 1)
    new_review = 1 - joined.mixed_new_accept
    known_review = 1 - joined.mixed_known_accept
    np.testing.assert_allclose(joined.mixed_new_share_among_referrals, new_review / (new_review + known_review))
    # Equal scaffold-stratum sizes give the two strata the same denominator.
    abstain = joined.mixed_new_novelty_abstain + joined.mixed_known_novelty_abstain
    joined["mixed_novelty_abstain_share_among_referrals"] = abstain / (new_review + known_review)
    joined["mixed_new_share_among_novelty_abstentions"] = joined.mixed_new_novelty_abstain / abstain.where(abstain > 0)
    details = pd.read_csv(TABLES / "table3-route-details.csv")
    details = details[(details.protocol == "mixed") & (details.method == "DecompCP-Mol")]
    novelty = details[details.route == "novelty_abstain"].set_index(keys).loc[joined.index]
    referrals = details[details.route == "all_review"].set_index(keys).loc[joined.index]
    np.testing.assert_allclose(joined.mixed_novelty_abstain_share_among_referrals, novelty.rejected / referrals.rejected)
    np.testing.assert_allclose(joined.mixed_new_share_among_novelty_abstentions, novelty.new_scaffold_purity, equal_nan=True)
    rows = []
    for group_key, g in joined.groupby(level=keys[:-1]):
        if sorted(g.index.get_level_values("seed")) != list(range(10)):
            continue
        # Preserve undefined metrics, including AUROC for a single-class retained set.
        row = dict(zip(keys[:-1], group_key), paired_seeds=len(g))
        row.update(g.mean(skipna=False).to_dict())
        row["mixed_new_share_among_novelty_abstentions_defined_seeds"] = g.mixed_new_share_among_novelty_abstentions.count()
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "table3-representative-panels.csv", index=False)
    print(result.groupby(["dataset","base"]).budget.count().to_string())


if __name__ == "__main__":
    main()
