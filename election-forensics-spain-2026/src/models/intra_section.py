import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def mesa_pair_tests(table: pd.DataFrame) -> pd.DataFrame:
    """Run a paired two-proportion test for each section and party."""
    required = {"cusec", "mesa", "votos_emitidos", "votos_candidatura"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    rows: list[dict[str, float | str]] = []
    for cusec, group in table.groupby("cusec"):
        for mesa, mesa_group in group.groupby("mesa"):
            successes = mesa_group["votos_candidatura"].sum()
            trials = mesa_group["votos_emitidos"].sum()
            if trials:
                z, p = stats.proportions_ztest([successes], [trials])
                rows.append({"cusec": str(cusec), "mesa": str(mesa), "statistic": z, "pvalue": p})

    result = pd.DataFrame(rows)
    if not result.empty:
        rejected, qvalues, _, _ = multipletests(
            result["pvalue"].to_numpy(), alpha=0.05, method="fdr_bh"
        )
        result["qvalue"] = qvalues
        result["significant"] = rejected
    return result
