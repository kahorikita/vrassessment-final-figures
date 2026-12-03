"""Recreate the four final figures from the existing preprocessed payloads."""

from __future__ import annotations

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
SCRIPTS = HERE / "scripts"
sys.path.insert(0, str(SCRIPTS))

import plot_between_session_amd2_reach_pnp_slide as between_session  # noqa: E402
import plot_control_v4 as control  # noqa: E402
import plot_fm_holm_correlations as fm  # noqa: E402
import plot_reaching_v3 as reaching  # noqa: E402


OUTPUT_ROOT = PROJECT_ROOT / "Prepro" / "plots" / "final_figures_20261203"


def main() -> None:
    control_out = OUTPUT_ROOT / "control"
    reaching_out = OUTPUT_ROOT / "reaching"
    fm_out = OUTPUT_ROOT / "fm_holm"
    between_out = OUTPUT_ROOT / "between_session"
    for path in (control_out, reaching_out, fm_out, between_out):
        path.mkdir(parents=True, exist_ok=True)

    # 1. Control-task publication figure and separate statistics table.
    control.plot_control_p_mep_oc_publication_figure(
        control_out / "control_p_mep_oc_kruskal_differences.png"
    )
    control.plot_control_p_mep_oc_stats_table(
        control_out / "control_p_mep_oc_kruskal_stats.png"
    )

    # 2. Reaching-task primary inside-box Y and P/NP figure and statistics.
    support_grouped = reaching.load_grouped_support_normalized_values()
    reaching.plot_reaching_inside_box_y_and_pnp_2x2(
        reaching_out / "reaching_inside_box_y_and_pnp_2x2.png",
        support_grouped,
    )
    reaching.plot_reaching_inside_box_y_and_pnp_2x2_stats(
        reaching_out / "reaching_inside_box_y_and_pnp_2x2_stats.png",
        support_grouped,
    )

    # 3. FM-UE correlations: AMD2 and P/NP without support, Holm corrected.
    fm.OUTPUT_DIR = fm_out
    fm.main()

    # 4. Between-session AMD2 and P/NP without-support slide.
    between_session.plot_between_session_amd2_reach_pnp_slide(
        between_out / "between_session_amd2_reaching_pnp_without_support.png"
    )
    print(f"Final figures saved to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
