"""Optional reproducible SVG charts for P4's development-set diagnostics.

Only plotting needs ReportLab; calibration and inference do not import it.
Run: python P4/plots.py --results P4/results
"""

import argparse
import csv
import json
from pathlib import Path


def make_plots(results_dir):
    """Create reliability.svg and accuracy_coverage.svg from saved numeric results."""
    try:
        from reportlab.graphics import renderSVG
        from reportlab.graphics.charts.lineplots import LinePlot
        from reportlab.graphics.shapes import Drawing, Group, Line, String
        from reportlab.graphics.widgets.markers import makeMarker
        from reportlab.lib import colors
    except ImportError as exc:
        raise RuntimeError("Plotting requires ReportLab: python -m pip install reportlab") from exc

    results_dir = Path(results_dir)
    with (results_dir / "reliability_bins.csv").open(newline="", encoding="utf-8") as stream:
        bins = list(csv.DictReader(stream))
    with (results_dir / "threshold_sweep.csv").open(newline="", encoding="utf-8") as stream:
        sweep = list(csv.DictReader(stream))
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))

    blue = colors.HexColor("#2463A6")
    orange = colors.HexColor("#C56A15")
    grey = colors.HexColor("#677180")
    dark = colors.HexColor("#172B41")

    def chart(title, subtitle, xlabel, ylabel):
        drawing = Drawing(640, 452)
        drawing.add(String(38, 424, title, fontName="Helvetica-Bold", fontSize=18, fillColor=dark))
        drawing.add(String(38, 403, subtitle, fontSize=10, fillColor=grey))
        plot = LinePlot()
        plot.x, plot.y = 78, 105
        plot.width, plot.height = 516, 249
        for axis in (plot.xValueAxis, plot.yValueAxis):
            axis.valueMin, axis.valueMax, axis.valueStep = 0, 1, 0.2
            axis.labelTextFormat = "%.1f"
            axis.labels.fontSize = 10
            axis.strokeColor = grey
        plot.yValueAxis.visibleGrid = True
        plot.yValueAxis.gridStrokeColor = colors.HexColor("#E1E6EC")
        drawing.add(plot)
        drawing.add(String(336, 62, xlabel, textAnchor="middle", fontSize=11, fillColor=dark))
        label = Group()
        label.add(String(0, 0, ylabel, textAnchor="middle", fontSize=11, fillColor=dark))
        label.translate(22, 230)
        label.rotate(90)
        drawing.add(label)
        return drawing, plot

    def legend(drawing, entries):
        xpos = 80
        for label, color, dashed in entries:
            line = Line(xpos, 379, xpos + 24, 379, strokeColor=color, strokeWidth=2)
            if dashed:
                line.strokeDashArray = [4, 3]
            drawing.add(line)
            drawing.add(String(xpos + 31, 375, label, fontSize=10, fillColor=dark))
            xpos += 163

    reliability, plot = chart(
        "Confidence calibration", "Development-set tuning diagnostics; empty bins are omitted.",
        "Mean confidence in bin", "Observed accuracy in bin",
    )
    series = []
    for stage in ("raw", "calibrated"):
        points = [(float(row["confidence"]), float(row["accuracy"])) for row in bins
                  if row["stage"] == stage and int(row["count"]) > 0]
        series.append(sorted(points))
    if not all(series):
        raise ValueError("Both raw and calibrated reliability bins must contain observations")
    plot.data = [series[0], series[1], [(0, 0), (1, 1)]]
    for index, color in enumerate((blue, orange, grey)):
        plot.lines[index].strokeColor = color
        plot.lines[index].strokeWidth = 2 if index < 2 else 1
        if index < 2:
            plot.lines[index].symbol = makeMarker("FilledCircle")
            plot.lines[index].symbol.size = 5
            plot.lines[index].symbol.fillColor = color
            plot.lines[index].symbol.strokeColor = color
        else:
            plot.lines[index].strokeDashArray = [4, 3]
    legend(reliability, [("Raw", blue, False), ("Calibrated", orange, False), ("Perfect calibration", grey, True)])
    reliability.add(String(78, 17, "Equal-width bins. These data were used to fit temperature; this is not a held-out estimate.",
                           fontSize=8, fillColor=grey))
    renderSVG.drawToFile(reliability, str(results_dir / "reliability.svg"))

    accuracy, plot = chart(
        "Accuracy and automated coverage", "Low-confidence patches are sent for human review.",
        "Fraction of patches accepted automatically", "Accuracy among accepted patches",
    )
    points = sorted((float(row["coverage"]), float(row["accepted_accuracy"])) for row in sweep
                    if int(row["accepted"]) > 0 and row["accepted_accuracy"] not in ("", "None", "null"))
    if not points:
        raise ValueError("Threshold sweep has no accepted predictions to plot")
    # Use every threshold when available; thinning is unnecessary for this small dev set.
    target = float(metrics.get("selection", {}).get("target_accuracy", 0.9))
    plot.data = [points, [(0, target), (1, target)]]
    plot.lines[0].strokeColor = blue
    plot.lines[0].strokeWidth = 1.5
    plot.lines[1].strokeColor = grey
    plot.lines[1].strokeWidth = 1
    plot.lines[1].strokeDashArray = [4, 3]
    legend(accuracy, [("Calibrated confidence", blue, False), (f"Target {target:.0%}", grey, True)])
    threshold = float(metrics["review_threshold"])
    chosen = next((row for row in sweep if float(row["threshold"]) == threshold), None)
    if chosen and int(chosen["accepted"]) > 0:
        coverage = float(chosen["coverage"])
        accepted_accuracy = float(chosen["accepted_accuracy"])
        marker = makeMarker("FilledCircle")
        marker.x = plot.x + plot.width * coverage
        marker.y = plot.y + plot.height * accepted_accuracy
        marker.size = 8
        marker.fillColor = orange
        marker.strokeColor = colors.white
        accuracy.add(marker)
        accuracy.add(String(78, 39, f"Selected: {coverage:.1%} coverage, {accepted_accuracy:.1%} accuracy; threshold {threshold:.4f}",
                            fontSize=10, fillColor=dark))
    accuracy.add(String(78, 17, "Policy selected on development data. Its accuracy target is empirical, not a deployment guarantee.",
                        fontSize=8, fillColor=grey))
    renderSVG.drawToFile(accuracy, str(results_dir / "accuracy_coverage.svg"))
    return [results_dir / "reliability.svg", results_dir / "accuracy_coverage.svg"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="P4/results")
    arguments = parser.parse_args()
    for output in make_plots(arguments.results):
        print(output)
