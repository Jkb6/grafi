import csv
import matplotlib.pyplot as plt
from matplotlib import colormaps
import pandas as pd
import scipy.stats as stats
import numpy as np

def plot_iq_scores(csv_file, score_source: str = 'mensa'):
    # Read CSV with pandas for robust header handling and types
    df = pd.read_csv(csv_file, skipinitialspace=True)
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    # Identify columns
    name_candidates = ['Model', 'Category', 'Name']
    name_col = next((c for c in name_candidates if c in df.columns), None) or df.columns[0]
    mensa_col = 'Mensa Norway'
    offline_col = 'Offline Test'
    date_col = 'Release Date'

    # Choose metric by source
    src = (score_source or 'mensa').strip().lower()
    if src not in ('mensa', 'offline'):
        src = 'mensa'
    metric_col = mensa_col if src == 'mensa' else offline_col
    if metric_col not in df.columns:
        raise ValueError(f"Column '{metric_col}' not found in CSV")

    # Coerce metric to numeric and drop missing
    df[metric_col] = pd.to_numeric(df[metric_col], errors='coerce')
    df_clean = df[[name_col, metric_col]].copy()
    if date_col in df.columns:
        df_clean[date_col] = df[date_col].astype(str).str.strip().str.strip('"')
        df_clean[date_col] = pd.to_datetime(df_clean[date_col], format='%d.%m.%Y', errors='coerce', dayfirst=True)
    df_clean = df_clean.dropna(subset=[metric_col])

    if df_clean.empty:
        print('No valid IQ values to plot.')
        return

    # Compute top-5 by chosen metric for color highlighting
    top_n = df_clean.nlargest(5, metric_col)
    n_top = len(top_n)
    cmap = colormaps['Blues']
    grad_vals = np.linspace(1.0, 0.6, n_top) if n_top > 0 else []
    top_model_colors = {top_n.iloc[i][name_col]: cmap(grad_vals[i]) for i in range(n_top)}

    # Order bars by release date if available; otherwise keep original order
    if date_col in df_clean.columns and df_clean[date_col].notna().any():
        df_ordered = df_clean.sort_values(by=date_col, kind='stable', na_position='last')
    else:
        df_ordered = df_clean

    models = df_ordered[name_col].astype(str).tolist()
    iq_scores = df_ordered[metric_col].astype(float).tolist()
    colors = [top_model_colors.get(m, 'skyblue') for m in models]

    plt.figure(figsize=(10, 6))
    plt.bar(models, iq_scores, color=colors)
    plt.xlabel('Model')
    plt.ylabel('IQ Score')
    title_src = 'Mensa Norway' if src == 'mensa' else 'Offline Test'
    plt.title(f'IQ Scores by Model - {title_src}')
    # Make model names go straight down and centered, give space at bottom
    plt.xticks(rotation='vertical', ha='center')
    plt.subplots_adjust(bottom=0.35)
    plt.tight_layout()
    plt.show()


def plotGaussian(path, score_source: str = 'offline'):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # Enable interactive dragging of labels in the GUI window.
    # Works in GUI backends (Qt5Agg, TkAgg, etc.). Not effective in static/inline backends.
    class DraggableText:
        def __init__(self, text):
            self.text = text
            self.press = None
            c = text.figure.canvas
            self._cid_press = c.mpl_connect('button_press_event', self.on_press)
            self._cid_release = c.mpl_connect('button_release_event', self.on_release)
            self._cid_motion = c.mpl_connect('motion_notify_event', self.on_motion)

        def on_press(self, event):
            if event.inaxes != self.text.axes:
                return
            contains, _ = self.text.contains(event)
            if not contains or event.xdata is None or event.ydata is None:
                return
            x0, y0 = self.text.get_position()
            self.press = (x0, y0, event.xdata, event.ydata)

        def on_motion(self, event):
            if self.press is None or event.xdata is None or event.ydata is None:
                return
            x0, y0, xpress, ypress = self.press
            self.text.set_position((x0 + (event.xdata - xpress), y0 + (event.ydata - ypress)))
            self.text.figure.canvas.draw_idle()

        def on_release(self, event):
            self.press = None

    # Read CSV with headers and normalize column names
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    # Expected columns based on your CSV example
    name_col_candidates = ['Category', 'Model', 'Name']
    mensa_col = 'Mensa Norway'
    offline_col = 'Offline Test'

    # Pick a name column
    name_col = None
    for c in name_col_candidates:
        if c in df.columns:
            name_col = c
            break
    if name_col is None:
        # Fallback to first column
        name_col = df.columns[0]

    # Choose score column
    src = (score_source or 'offline').strip().lower()
    if src not in ('mensa', 'offline'):
        src = 'offline'
    score_col = mensa_col if src == 'mensa' else offline_col
    if score_col not in df.columns:
        raise ValueError(f"Column '{score_col}' not found in CSV")

    # Coerce to numeric and drop missing
    df[score_col] = pd.to_numeric(df[score_col], errors='coerce')
    df_clean = df[[name_col, score_col]].dropna()
    df_clean.columns = ['Model', 'IQ']
    # Convert to int for positioning/labels
    try:
        df_clean['IQ'] = df_clean['IQ'].astype(int)
    except Exception:
        df_clean['IQ'] = df_clean['IQ'].round().astype(int)

    if df_clean.empty:
        print('No valid IQ values to plot.')
        return

    # Generate Gaussian distribution (fixed human-like mean/std)
    mean_iq = 100
    std_iq = 15

    x = np.linspace(df_clean['IQ'].min() - 20, df_clean['IQ'].max() + 20, 500)
    y = (1 / (std_iq * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean_iq) / std_iq) ** 2)

    # Plot the Gaussian curve
    plt.plot(x, y, color='blue', linewidth=2,
             label=f"Gaussian Fit\nMean={mean_iq:.1f}, Std={std_iq:.1f}")

    # Plot MODEL:IQ pairs on the Gaussian curve
    label_dx = 1.0  # horizontal gap between dot and text

    # Build and sort entries by IQ, then place labels with smart overlap handling
    entries = list(zip(df_clean['IQ'].astype(int).tolist(), df_clean['Model'].astype(str).tolist()))
    entries.sort(key=lambda t: t[0])

    # Group by identical IQ to detect overlapping nodes (same x, same y)
    grouped = []  # list of tuples (iq_val, [models...])
    i = 0
    n = len(entries)
    while i < n:
        iq_val = entries[i][0]
        models = [entries[i][1]]
        j = i + 1
        while j < n and entries[j][0] == iq_val:
            models.append(entries[j][1])
            j += 1
        grouped.append((iq_val, models))
        i = j

    # Peak-area suppression settings
    y_max_val = 1 / (std_iq * np.sqrt(2 * np.pi))
    peak_threshold = 0.9 * y_max_val  # consider near-peak if density >= 90% of max
    min_iq_gap_peak = 0  # require at least this IQ gap to place another normal label near peak
    last_labeled_iq_peak = None

    # Callout settings for special models (conditional by source)
    if src == 'offline':
        # offline: callout for o3-pro, GPT-5 variants, and Gemini Pro (Vision)
        special_keys = ['o3-pro', 'gpt-5', 'gpt-5-pro', 'gemini pro (vision)', 'gemini pro vision']
    elif src == 'mensa':
        # mensa/online: callout for Gemini Thinking
        special_keys = ['gemini thinking']
    else:
        special_keys = []
    callout_dx = 12.0  # IQ units horizontally
    callout_dy = 0.003  # vertical offset in density units
    callout_flip = True

    # Hold references so drag handlers aren't garbage-collected
    draggables = []

    def annotate_callout(iq_val, y_val, text):
        nonlocal callout_flip, draggables
        # choose side: put label to the right for low IQ, left for high IQ
        to_right = iq_val <= mean_iq
        dx = callout_dx if to_right else -callout_dx
        dy = (callout_dy if callout_flip else -callout_dy)
        callout_flip = not callout_flip
        ha = 'left' if to_right else 'right'
        ann = plt.annotate(
            text,
            xy=(iq_val, y_val),
            xytext=(iq_val + dx, y_val + dy),
            textcoords='data',
            ha=ha,
            va='center',
            fontsize=12,
            arrowprops=dict(arrowstyle='-', color='gray', lw=1.0)
        )
        # Make the annotation draggable (Matplotlib provides this helper)
        try:
            d = ann.draggable(True)
            draggables.append(d)
        except Exception:
            pass

    def _is_special(name: str):
        n = str(name).strip().lower()
        return any(key in n for key in special_keys)

    right_side = True  # toggle first side per group
    for iq_val, models in grouped:
        y_val = (1 / (std_iq * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((iq_val - mean_iq) / std_iq) ** 2)
        # Draw all overlapping points
        for _ in models:
            plt.scatter(iq_val, y_val, color='black', zorder=5)

        # Always annotate special models with callouts (based on keywords)
        specials = [m for m in models if _is_special(m)]
        others = [m for m in models if not _is_special(m)]
        for m in specials:
            annotate_callout(iq_val, y_val, m)

        # Peak suppression for non-special names
        near_peak = y_val >= peak_threshold
        suppress_normal_labels = False
        if near_peak and last_labeled_iq_peak is not None and abs(iq_val - last_labeled_iq_peak) < min_iq_gap_peak:
            suppress_normal_labels = True

        if len(models) == 1:
            # Single item, alternate side
            label_target = others[0] if others else None
            if label_target and not suppress_normal_labels:
                if right_side:
                    t = plt.text(iq_val + label_dx, y_val, label_target, fontsize=12, ha='left', va='center')
                else:
                    t = plt.text(iq_val - label_dx, y_val, label_target, fontsize=12, ha='right', va='center')
                draggables.append(DraggableText(t))
                right_side = not right_side
                if near_peak:
                    last_labeled_iq_peak = iq_val
        elif len(models) == 2:
            # Two overlapping: place on opposite sides, starting from toggle
            if not suppress_normal_labels:
                # Use only non-specials for side labels
                if len(others) == 1:
                    # Only one non-special to place
                    if right_side:
                        t = plt.text(iq_val + label_dx, y_val, others[0], fontsize=12, ha='left', va='center')
                    else:
                        t = plt.text(iq_val - label_dx, y_val, others[0], fontsize=12, ha='right', va='center')
                    draggables.append(DraggableText(t))
                elif len(others) >= 2:
                    if right_side:
                        t1 = plt.text(iq_val + label_dx, y_val, others[0], fontsize=12, ha='left', va='center')
                        t2 = plt.text(iq_val - label_dx, y_val, others[1], fontsize=12, ha='right', va='center')
                    else:
                        t1 = plt.text(iq_val - label_dx, y_val, others[0], fontsize=12, ha='right', va='center')
                        t2 = plt.text(iq_val + label_dx, y_val, others[1], fontsize=12, ha='left', va='center')
                    draggables.append(DraggableText(t1))
                    draggables.append(DraggableText(t2))
                right_side = not right_side
                if near_peak:
                    last_labeled_iq_peak = iq_val
        elif len(models) == 3:
            # Three overlapping: combine two names on the LEFT with a comma, third on the right
            if not suppress_normal_labels:
                # Build from remaining others
                if len(others) == 1:
                    # Place single remaining on toggle side
                    if right_side:
                        t = plt.text(iq_val + label_dx, y_val, others[0], fontsize=12, ha='left', va='center')
                    else:
                        t = plt.text(iq_val - label_dx, y_val, others[0], fontsize=12, ha='right', va='center')
                    draggables.append(DraggableText(t))
                elif len(others) == 2:
                    left_label = f"{others[0]}, {others[1]}"
                    t = plt.text(iq_val - label_dx, y_val, left_label, fontsize=12, ha='right', va='center')
                    draggables.append(DraggableText(t))
                elif len(others) >= 3:
                    left_label = f"{others[0]}, {others[1]}"
                    right_label = others[2]
                    t1 = plt.text(iq_val - label_dx, y_val, left_label, fontsize=12, ha='right', va='center')
                    t2 = plt.text(iq_val + label_dx, y_val, right_label, fontsize=12, ha='left', va='center')
                    draggables.append(DraggableText(t1))
                    draggables.append(DraggableText(t2))
                # After using sides, flip toggle and mark
                right_side = not right_side
                if near_peak:
                    last_labeled_iq_peak = iq_val
        else:
            # 4+ overlapping: place first half left (comma-joined), second half right (comma-joined)
            if not suppress_normal_labels and len(others) > 0:
                mid = max(1, len(others) // 2)
                left_label = ", ".join(others[:mid])
                right_label = ", ".join(others[mid:]) if mid < len(others) else None
                t_left = plt.text(iq_val - label_dx, y_val, left_label, fontsize=12, ha='right', va='center')
                draggables.append(DraggableText(t_left))
                if right_label:
                    t_right = plt.text(iq_val + label_dx, y_val, right_label, fontsize=12, ha='left', va='center')
                    draggables.append(DraggableText(t_right))
                right_side = not right_side
                if near_peak:
                    last_labeled_iq_peak = iq_val

    title_src = 'Mensa' if src == 'mensa' else 'Offline'
    plt.title(f"Human-like IQ Gaussian Distribution of Models — {title_src} Test")
    plt.xlabel('IQ Score')
    plt.ylabel('Probability Density')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plotTimeScale(path, top_only: bool = False, fit_degree: int = 1, y_min=None, y_max=None, start_date=None, end_date=None,
                  score_source: str = 'average'):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.dates import MonthLocator, DateFormatter
    import matplotlib.dates as mdates

    # Read CSV and normalize column names (strip spaces/quotes)
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    # Expected columns
    mensa_col = 'Mensa Norway'
    offline_col = 'Offline Test'
    date_col = 'Release Date'

    # Coerce IQ columns to numeric
    if mensa_col in df.columns:
        df[mensa_col] = pd.to_numeric(df[mensa_col], errors='coerce')
    else:
        df[mensa_col] = np.nan

    if offline_col in df.columns:
        df[offline_col] = pd.to_numeric(df[offline_col], errors='coerce')
    else:
        df[offline_col] = np.nan

    # Parse dates in format DD.MM.YYYY (possibly quoted)
    if date_col in df.columns:
        df[date_col] = df[date_col].astype(str).str.strip().str.strip('"')
        df[date_col] = pd.to_datetime(df[date_col], format='%d.%m.%Y', errors='coerce', dayfirst=True)
    else:
        raise ValueError('Release Date column not found in CSV')

    # Drop rows with invalid dates
    df = df.dropna(subset=[date_col])

    # Optional time range filtering
    def _to_ts(val):
        if val is None:
            return None
        try:
            return pd.to_datetime(val, dayfirst=True, errors='coerce')
        except Exception:
            return None

    start_ts = _to_ts(start_date)
    end_ts = _to_ts(end_date)
    if start_ts is not None:
        df = df[df[date_col] >= start_ts]
    if end_ts is not None:
        df = df[df[date_col] <= end_ts]

    if df.empty:
        print('No data in the selected time range.')
        return

    # Choose metric per row
    source = (score_source or 'average').strip().lower()
    if source not in ('average', 'mensa', 'offline', 'both'):
        source = 'average'
    if source == 'average':
        df['Metric'] = df[[mensa_col, offline_col]].mean(axis=1, skipna=True)
        metric_label = 'Average IQ'
    elif source == 'mensa':
        df['Metric'] = df[mensa_col]
        metric_label = 'Mensa IQ'
    else:  # 'offline'
        df['Metric'] = df[offline_col]
        metric_label = 'Offline IQ'
    # Add explicit Month column for robust grouping
    df['Month'] = df[date_col].dt.to_period('M')

    # Special case: plot both Mensa and Offline on the same graph
    if source == 'both':
        # Build monthly series for both metrics
        if not top_only:
            monthly_m = (
                df.groupby('Month')[mensa_col].mean().dropna().sort_index()
            )
            monthly_o = (
                df.groupby('Month')[offline_col].mean().dropna().sort_index()
            )
            title = 'Mensa and Offline IQ per Month'
            mensa_label = 'Mensa (monthly)'
            offline_label = 'Offline (monthly)'
        else:
            df_m = df[df[mensa_col].notna()].copy()
            df_o = df[df[offline_col].notna()].copy()
            monthly_m = pd.Series(dtype=float)
            monthly_o = pd.Series(dtype=float)
            if not df_m.empty:
                idx_m = df_m.groupby('Month')[mensa_col].idxmax()
                top_m = df_m.loc[idx_m].copy().sort_values('Month')
                monthly_m = top_m.set_index('Month')[mensa_col]
            if not df_o.empty:
                idx_o = df_o.groupby('Month')[offline_col].idxmax()
                top_o = df_o.loc[idx_o].copy().sort_values('Month')
                monthly_o = top_o.set_index('Month')[offline_col]
            title = 'Top Model Mensa and Offline IQ per Month'
            mensa_label = 'Top Mensa (monthly)'
            offline_label = 'Top Offline (monthly)'

        # Convert indices for plotting
        if not monthly_m.empty:
            monthly_m.index = monthly_m.index.to_timestamp()
        if not monthly_o.empty:
            monthly_o.index = monthly_o.index.to_timestamp()

        if monthly_m.empty and monthly_o.empty:
            print('No monthly data to plot.')
            return

        # Plot both series
        fig, ax = plt.subplots(figsize=(10, 6))
        if not monthly_m.empty:
            ax.scatter(monthly_m.index, monthly_m.values, color='tab:blue', s=30, label=mensa_label)
        if not monthly_o.empty:
            ax.scatter(monthly_o.index, monthly_o.values, color='tab:green', s=30, label=offline_label)

        # Best-fit per series
        def _fit_and_plot(series, color, deg):
            import matplotlib.dates as mdates
            if series is None or len(series) < 2:
                return
            x = mdates.date2num(series.index.to_pydatetime())
            y = series.values.astype(float)
            d = int(max(1, min(deg, len(x) - 1)))
            try:
                coeffs = np.polyfit(x, y, deg=d)
                x_fit = np.linspace(x.min(), x.max(), 200)
                y_fit = np.polyval(coeffs, x_fit)
                ax.plot(mdates.num2date(x_fit), y_fit, color=color, linewidth=2,
                        label=(f'{("Linear" if d==1 else f"Degree {d}") } best fit'))
            except Exception:
                pass

        if not monthly_m.empty:
            _fit_and_plot(monthly_m, 'tab:blue', fit_degree)
        if not monthly_o.empty:
            _fit_and_plot(monthly_o, 'tab:green', fit_degree)

        ax.set_title(title)
        ax.set_xlabel('Month')
        ax.set_ylabel('IQ')
        if (y_min is not None) or (y_max is not None):
            if (y_min is not None) and (y_max is not None) and (y_min >= y_max):
                y_min, y_max = y_max, y_min
            ax.set_ylim(bottom=y_min, top=y_max)
        ax.grid(True, linestyle='--', alpha=0.5)

        # Format x-axis
        combined_len = len(monthly_m) + len(monthly_o)
        ax.xaxis.set_major_locator(MonthLocator(interval=max(1, combined_len // 12 if combined_len else 1)))
        ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        ax.legend()
        plt.tight_layout()
        plt.show()
        return

    # Decide monthly aggregation: average (default) or top-only
    if not top_only:
        monthly = (
            df.groupby('Month')['Metric']
              .mean()
              .dropna()
              .sort_index()
        )
        monthly.index = monthly.index.to_timestamp()
        series_label = metric_label
        base = 'per Month'
        title = f'{series_label} {base}' if source != 'average' else 'Average IQ per Month (Mensa Norway + Offline Test)'
        top_rows = None
    else:
        df_valid = df[df['Metric'].notna()].copy()
        if df_valid.empty:
            print('No monthly data to plot.')
            return
        # For each month, take the row index with the maximum IQ_Avg
        idx = df_valid.groupby('Month')['Metric'].idxmax()
        top_rows = df_valid.loc[idx].copy().sort_values('Month')
        monthly = top_rows.set_index('Month')['Metric']
        monthly.index = monthly.index.to_timestamp()
        series_label = f'Top Model {metric_label}'
        title = f'{series_label} per Month'

    if monthly.empty:
        print('No monthly data to plot.')
        return

    # Plot: scatter observations and best-fit line instead of connecting dots
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(monthly.index, monthly.values, color='tab:blue', s=30, label=f'{series_label} (monthly)')

    # Build a best-fit polynomial over time (default linear)
    x = mdates.date2num(monthly.index.to_pydatetime())
    y = monthly.values.astype(float)
    if len(x) >= 2:
        deg = int(max(1, min(fit_degree, len(x) - 1)))
        try:
            coeffs = np.polyfit(x, y, deg=deg)
            x_fit = np.linspace(x.min(), x.max(), 200)
            y_fit = np.polyval(coeffs, x_fit)
            ax.plot(mdates.num2date(x_fit), y_fit, color='tab:orange', linewidth=2,
                    label=('Linear best fit' if deg == 1 else f'Degree {deg} best fit'))
        except Exception:
            # Fallback: skip best-fit if something goes wrong
            pass

    ax.set_title(title)
    ax.set_xlabel('Month')
    ax.set_ylabel(series_label)
    # Optional custom y-axis range
    if (y_min is not None) or (y_max is not None):
        if (y_min is not None) and (y_max is not None) and (y_min >= y_max):
            # If bounds are reversed or equal, swap them to avoid errors
            y_min, y_max = y_max, y_min
        ax.set_ylim(bottom=y_min, top=y_max)
    ax.grid(True, linestyle='--', alpha=0.5)

    # Format x-axis ticks nicely
    ax.xaxis.set_major_locator(MonthLocator(interval=max(1, len(monthly) // 12)))
    ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # # Optionally annotate top model names when top_only and a name column exists
    # if top_only and top_rows is not None:
    #     # Try to identify a name column
    #     name_col = None
    #     for cand in ['Category', 'Model', 'Name']:
    #         if cand in df.columns:
    #             name_col = cand
    #             break
    #     if name_col is not None and name_col in top_rows.columns:
    #         months = top_rows.index.to_period('M').to_timestamp()
    #         for x, y, name in zip(months, top_rows['IQ_Avg'].values, top_rows[name_col].astype(str).values):
    #             ax.text(x, y + 0.5, name, fontsize=8, ha='center', va='bottom', rotation=45)

    ax.legend()
    plt.tight_layout()
    plt.show()

def plotProjection(path, months_ahead: int = 12, top_only: bool = False, fit_degree: int = 1,
                   y_min=None, y_max=None, start_date=None, end_date=None, score_source: str = 'average'):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.dates import MonthLocator, DateFormatter
    import matplotlib.dates as mdates

    # Read CSV and normalize column names (strip spaces/quotes)
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    mensa_col = 'Mensa Norway'
    offline_col = 'Offline Test'
    date_col = 'Release Date'

    # Coerce IQ columns to numeric
    if mensa_col in df.columns:
        df[mensa_col] = pd.to_numeric(df[mensa_col], errors='coerce')
    else:
        df[mensa_col] = np.nan
    if offline_col in df.columns:
        df[offline_col] = pd.to_numeric(df[offline_col], errors='coerce')
    else:
        df[offline_col] = np.nan

    # Parse dates in format DD.MM.YYYY (possibly quoted)
    if date_col in df.columns:
        df[date_col] = df[date_col].astype(str).str.strip().str.strip('"')
        df[date_col] = pd.to_datetime(df[date_col], format='%d.%m.%Y', errors='coerce', dayfirst=True)
    else:
        raise ValueError('Release Date column not found in CSV')

    # Drop invalid dates
    df = df.dropna(subset=[date_col])

    # Optional time filtering
    def _to_ts(val):
        if val is None:
            return None
        try:
            return pd.to_datetime(val, dayfirst=True, errors='coerce')
        except Exception:
            return None

    start_ts = _to_ts(start_date)
    end_ts = _to_ts(end_date)
    if start_ts is not None:
        df = df[df[date_col] >= start_ts]
    if end_ts is not None:
        df = df[df[date_col] <= end_ts]
    if df.empty:
        print('No data in the selected time range.')
        return

    # Choose metric per row
    source = (score_source or 'average').strip().lower()
    if source not in ('average', 'mensa', 'offline', 'both'):
        source = 'average'
    if source == 'average':
        df['Metric'] = df[[mensa_col, offline_col]].mean(axis=1, skipna=True)
        metric_label = 'Average IQ'
    elif source == 'mensa':
        df['Metric'] = df[mensa_col]
        metric_label = 'Mensa IQ'
    else:  # 'offline'
        df['Metric'] = df[offline_col]
        metric_label = 'Offline IQ'
    df['Month'] = df[date_col].dt.to_period('M')

    # Monthly series
    if score_source == 'both':
        # Build Mensa and Offline monthly series
        if not top_only:
            monthly_m = df.groupby('Month')[mensa_col].mean().dropna().sort_index()
            monthly_o = df.groupby('Month')[offline_col].mean().dropna().sort_index()
            series_label_m = 'Mensa IQ'
            series_label_o = 'Offline IQ'
            title = f'Projection (+{months_ahead} mo) for Mensa and Offline (monthly averages)'
        else:
            df_m = df[df[mensa_col].notna()].copy()
            df_o = df[df[offline_col].notna()].copy()
            monthly_m = pd.Series(dtype=float)
            monthly_o = pd.Series(dtype=float)
            if not df_m.empty:
                idx_m = df_m.groupby('Month')[mensa_col].idxmax()
                top_m = df_m.loc[idx_m].copy().sort_values('Month')
                monthly_m = top_m.set_index('Month')[mensa_col]
            if not df_o.empty:
                idx_o = df_o.groupby('Month')[offline_col].idxmax()
                top_o = df_o.loc[idx_o].copy().sort_values('Month')
                monthly_o = top_o.set_index('Month')[offline_col]
            series_label_m = 'Top Model Mensa IQ'
            series_label_o = 'Top Model Offline IQ'
            title = f'Projection (+{months_ahead} mo) for Mensa and Offline (top per month)'

        if monthly_m.empty and monthly_o.empty:
            print('No monthly data to plot.')
            return

        # Convert PeriodIndex to timestamps
        if not monthly_m.empty:
            monthly_m.index = monthly_m.index.to_timestamp()
        if not monthly_o.empty:
            monthly_o.index = monthly_o.index.to_timestamp()

        # Helper to fit and project series
        def _fit_and_project(series):
            import matplotlib.dates as mdates
            if series is None or len(series) < 2:
                return None
            x = mdates.date2num(series.index.to_pydatetime())
            y = series.values.astype(float)
            d = int(max(1, min(fit_degree, len(x) - 1)))
            try:
                coeffs = np.polyfit(x, y, deg=d)
            except Exception:
                return None
            # Build future months timeline based on last historical index
            last_period = series.index[-1].to_period('M')
            future_periods = [last_period + i for i in range(1, max(0, int(months_ahead)) + 1)]
            future_ts = pd.to_datetime(pd.PeriodIndex(future_periods, freq='M').to_timestamp()) if future_periods else []
            x_hist_line = np.linspace(x.min(), x.max(), 200)
            y_hist_line = np.polyval(coeffs, x_hist_line)
            if len(future_ts) > 0:
                x_future = mdates.date2num(pd.to_datetime(future_ts).to_pydatetime())
                x_future_line = np.linspace(x.max(), x_future.max(), 120)
                y_future_line = np.polyval(coeffs, x_future_line)
            else:
                x_future = np.array([])
                x_future_line = np.array([])
                y_future_line = np.array([])
            return dict(
                x_hist_line=x_hist_line,
                y_hist_line=y_hist_line,
                x_future_line=x_future_line,
                y_future_line=y_future_line,
                x_future_points=x_future,
                future_ts=future_ts,
            )

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        # Mensa
        if not monthly_m.empty:
            ax.scatter(monthly_m.index, monthly_m.values, color='tab:blue', s=30, label=f'{series_label_m} (monthly)')
            pack = _fit_and_project(monthly_m)
            if pack is not None:
                ax.plot(mdates.num2date(pack['x_hist_line']), pack['y_hist_line'], color='tab:blue', linewidth=2, label='Mensa fit')
                if pack['x_future_line'].size > 0:
                    ax.plot(mdates.num2date(pack['x_future_line']), pack['y_future_line'], color='tab:blue', linewidth=2, linestyle='--', label=f'Mensa projection (+{months_ahead} mo)')
                    ax.scatter(mdates.num2date(pack['x_future_points']), np.polyval(np.polyfit(mdates.date2num(monthly_m.index.to_pydatetime()), monthly_m.values.astype(float), deg=int(max(1, min(fit_degree, len(monthly_m) - 1)))), pack['x_future_points']), color='tab:blue', s=25, marker='x')

        # Offline
        if not monthly_o.empty:
            ax.scatter(monthly_o.index, monthly_o.values, color='tab:green', s=30, label=f'{series_label_o} (monthly)')
            pack = _fit_and_project(monthly_o)
            if pack is not None:
                ax.plot(mdates.num2date(pack['x_hist_line']), pack['y_hist_line'], color='tab:green', linewidth=2, label='Offline fit')
                if pack['x_future_line'].size > 0:
                    ax.plot(mdates.num2date(pack['x_future_line']), pack['y_future_line'], color='tab:green', linewidth=2, linestyle='--', label=f'Offline projection (+{months_ahead} mo)')
                    ax.scatter(mdates.num2date(pack['x_future_points']), np.polyval(np.polyfit(mdates.date2num(monthly_o.index.to_pydatetime()), monthly_o.values.astype(float), deg=int(max(1, min(fit_degree, len(monthly_o) - 1)))), pack['x_future_points']), color='tab:green', s=25, marker='x')

        ax.set_title(title)
        ax.set_xlabel('Month')
        ax.set_ylabel('IQ')
        if (y_min is not None) or (y_max is not None):
            if (y_min is not None) and (y_max is not None) and (y_min >= y_max):
                y_min, y_max = y_max, y_min
            ax.set_ylim(bottom=y_min, top=y_max)
        ax.grid(True, linestyle='--', alpha=0.5)

        n = len(monthly_m) + len(monthly_o)
        ax.xaxis.set_major_locator(MonthLocator(interval=max(1, n // 12 if n else 1)))
        ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        ax.legend()
        plt.tight_layout()
        plt.show()
        return

    if not top_only:
        monthly = (
            df.groupby('Month')['Metric']
              .mean()
              .dropna()
              .sort_index()
        )
        series_label = metric_label
        base = 'projection based on monthly '
        title = f'Projection (+{months_ahead} mo) based on monthly {source if source != "average" else "average"}'
    else:
        df_valid = df[df['Metric'].notna()].copy()
        if df_valid.empty:
            print('No monthly data to plot.')
            return
        idx = df_valid.groupby('Month')['Metric'].idxmax()
        top_rows = df_valid.loc[idx].copy().sort_values('Month')
        monthly = top_rows.set_index('Month')['Metric']
        series_label = f'Top Model {metric_label}'
        title = f'Projection (+{months_ahead} mo) based on monthly top model {source if source != "average" else "average"}'

    if monthly.empty:
        print('No monthly data to plot.')
        return

    # Convert index to timestamps for plotting and fitting
    monthly.index = monthly.index.to_timestamp()

    x = mdates.date2num(monthly.index.to_pydatetime())
    y = monthly.values.astype(float)

    if len(x) < 2:
        print('Not enough points to fit a trend line (need at least 2 months).')
        return

    # Fit polynomial trend
    deg = int(max(1, min(fit_degree, len(x) - 1)))
    try:
        coeffs = np.polyfit(x, y, deg=deg)
    except Exception as e:
        print(f'Could not fit a polynomial of degree {deg}: {e}')
        return

    # Build future months index
    last_period = monthly.index[-1].to_period('M')
    future_periods = [last_period + i for i in range(1, max(0, int(months_ahead)) + 1)]
    future_ts = pd.to_datetime(pd.PeriodIndex(future_periods, freq='M').to_timestamp()) if future_periods else []

    # Prepare lines
    x_hist_line = np.linspace(x.min(), x.max(), 200)
    y_hist_line = np.polyval(coeffs, x_hist_line)

    if len(future_ts) > 0:
        x_future = mdates.date2num(pd.to_datetime(future_ts).to_pydatetime())
        x_future_line = np.linspace(x.max(), x_future.max(), 120)
        y_future_line = np.polyval(coeffs, x_future_line)
    else:
        x_future = np.array([])
        x_future_line = np.array([])
        y_future_line = np.array([])

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    # Historical points
    ax.scatter(monthly.index, monthly.values, color='tab:blue', s=30, label=f'{series_label} (monthly)')
    # Fitted trend over history
    ax.plot(mdates.num2date(x_hist_line), y_hist_line, color='tab:orange', linewidth=2,
            label=('Linear fit' if deg == 1 else f'Degree {deg} fit'))
    # Projected trend
    if x_future_line.size > 0:
        ax.plot(mdates.num2date(x_future_line), y_future_line, color='tab:orange', linewidth=2, linestyle='--',
                label=f'Projection (+{months_ahead} mo)')
        # Optional markers for month projections
        ax.scatter(mdates.num2date(x_future), np.polyval(coeffs, x_future), color='tab:orange', s=25, marker='x')

    ax.set_title(title)
    ax.set_xlabel('Month')
    ax.set_ylabel(series_label)
    if (y_min is not None) or (y_max is not None):
        if (y_min is not None) and (y_max is not None) and (y_min >= y_max):
            y_min, y_max = y_max, y_min
        ax.set_ylim(bottom=y_min, top=y_max)
    ax.grid(True, linestyle='--', alpha=0.5)

    # Axis formatting
    n = len(monthly) + (len(future_ts) if isinstance(future_ts, (list, np.ndarray)) else 0)
    ax.xaxis.set_major_locator(MonthLocator(interval=max(1, n // 12)))
    ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    ax.legend()
    plt.tight_layout()
    plt.show()

def alternativeProjection(months_ahead: int = 12, y_min=None, y_max=None):
    """Projection scenarios (linear, logistic, piecewise, jump-diffusion) extended
    into the future for the specified number of months (default 12) with a
    unified visual style matching the other projection plots.

    Parameters
    ----------
    months_ahead : int
        Months to extend projections (approx converted to days @ 30.4375).
    y_min, y_max : float | None
        Optional y-axis bounds.
    """
    import pandas as pd

    # Load the CSV the user uploaded
    file_path = "rank-by-test-source (2).csv"
    df = pd.read_csv(file_path)
        
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.optimize import curve_fit

    # The date strings have extra spaces/quotes, let's clean more robustly
    df_clean = df.copy()
    df_clean.columns = [c.strip('" ') for c in df_clean.columns]

    # Strip quotes and whitespace properly
    df_clean["Release Date"] = df_clean["Release Date"].astype(str).str.replace('"', "").str.strip()
    df_clean["Release Date"] = pd.to_datetime(df_clean["Release Date"], format="%d.%m.%Y", errors="coerce")

    # Sort by date
    df_clean = df_clean.sort_values("Release Date")

    # Convert to numeric time axis
    t0 = df_clean["Release Date"].min()
    df_clean["t"] = (df_clean["Release Date"] - t0).dt.days

    df_clean[["Category", "Release Date", "Mensa Norway", "Offline Test", "t"]]

    # Approximate future horizon in days for the requested months
    days_ahead = int(max(0, months_ahead) * 30.4375)  # average Gregorian month length

    # Define model functions
    def linear(t, a, b):
        return a * t + b

    def logistic(t, K, r, t_mid):
        return K / (1 + np.exp(-r * (t - t_mid)))

    def piecewise_linear(t, a1, b1, a2, b2, t_break):
        return np.where(t < t_break, a1 * t + b1, a2 * (t - t_break) + (a1 * t_break + b1))

    # Function to fit and plot scenarios
    def fit_and_plot(y, label):
        t = df_clean["t"].values
        import matplotlib.dates as mdates
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(df_clean["Release Date"], y, label="Observed", color="black", s=30, zorder=4)

        # Linear fit
        popt_lin, _ = curve_fit(linear, t, y)
        t_proj_end = t.max() + days_ahead
        t_proj = np.linspace(t.min(), t_proj_end, 300)
        y_lin = linear(t_proj, *popt_lin)
        ax.plot(t0 + pd.to_timedelta(t_proj, unit="D"), y_lin, label=f"Linear (+{months_ahead} mo)", color="tab:orange", linewidth=2)

        # Logistic fit
        try:
            K_init = max(y) + 20
            popt_log, _ = curve_fit(logistic, t, y, p0=[K_init, 0.05, np.median(t)], maxfev=5000)
            y_log = logistic(t_proj, *popt_log)
            ax.plot(t0 + pd.to_timedelta(t_proj, unit="D"), y_log, label=f"Logistic (+{months_ahead} mo)", color="tab:green", linewidth=2)
        except:
            pass

        # Piecewise linear fit (simplified: fix breakpoint at median t)
        t_break = np.median(t)
        def pwl_fixed(t, a1, b1, a2, b2):
            return piecewise_linear(t, a1, b1, a2, b2, t_break)
        try:
            popt_pwl, _ = curve_fit(pwl_fixed, t, y)
            y_pwl = pwl_fixed(t_proj, *popt_pwl)
            ax.plot(
                t0 + pd.to_timedelta(t_proj, unit="D"),
                y_pwl,
                label=f"Piecewise (+{months_ahead} mo) break @ {t0 + pd.to_timedelta(t_break, unit='D'):%Y-%m-%d}",
                color="tab:purple",
                linewidth=2,
                linestyle='-.'
            )
        except:
            pass

        # Jump-diffusion simulation (Monte Carlo paths)
        np.random.seed(0)
        mu, sigma, lam, jump_size = 0.05, 1.5, 0.01, 8
        n_steps = max(1, days_ahead)
        dt = 1
        paths = []
        for _ in range(20):
            vals = [y[-1]]
            for _step in range(1, n_steps):
                drift = mu * dt
                diffusion = sigma * np.random.randn() * np.sqrt(dt)
                jump = jump_size if np.random.rand() < lam else 0
                vals.append(vals[-1] + drift + diffusion + jump)
            paths.append(vals)
        t_jump = np.linspace(t.max(), t.max() + n_steps, n_steps)
        for path in paths:
            ax.plot(t0 + pd.to_timedelta(t_jump, unit="D"), path, alpha=0.18, color="red", linewidth=1)
        # Proxy handle for legend
        ax.plot([], [], color="red", alpha=0.5, linewidth=2, label=f"Jump-diffusion paths (+{months_ahead} mo)")

        # Axis formatting & style (match other functions)
        ax.set_title(f"Projection Scenarios — {label} (next {months_ahead} mo)")
        ax.set_ylabel("IQ Score")
        ax.set_xlabel("Date")
        # Apply y-limits carefully; don't reassign outer-scope y_min/y_max (would cause UnboundLocalError)
        if (y_min is not None) or (y_max is not None):
            ylim_bottom, ylim_top = y_min, y_max
            if (y_min is not None) and (y_max is not None) and (y_min >= y_max):
                # swap locally if user reversed them
                ylim_bottom, ylim_top = y_max, y_min
            ax.set_ylim(bottom=ylim_bottom, top=ylim_top)
        # Date ticks monthly
        unique_days = (df_clean['Release Date'].nunique())
        interval = max(1, unique_days // 12)  # heuristic
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        for label_txt in ax.get_xticklabels():
            label_txt.set_rotation(45)
            label_txt.set_ha('right')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(frameon=False)
        fig.tight_layout()
        plt.show()

    # Run for both Mensa Norway and Offline Test
    fit_and_plot(df_clean["Mensa Norway"].values, "Mensa Norway")
    fit_and_plot(df_clean["Offline Test"].values, "Offline Test")

def jumpDiffusion(path: str = 'rank-by-test-source (2).csv',
                 score_source: str = 'average',
                 months_ahead: int = 12,
                 top_only: bool = False,
                 n_paths: int = 300,
                 seed: int | None = 0,
                 y_min=None,
                 y_max=None,
                 extremity=1.0,
                 anchor_to_september: bool = False,
                 band_level: float = 0.90):
    """Jump-diffusion Monte Carlo projection of IQ scores with adjustable extremity.

    Simulates future IQ trajectories using a simple discrete-time
    Merton-style jump diffusion on a monthly aggregated series.

    Parameters
    ----------
    path : str
        CSV file path.
    score_source : {'average','mensa','offline','both'}
        Which metric to model. 'both' produces separate subplots.
    months_ahead : int
        Number of future monthly steps to simulate.
    top_only : bool
        If True, use top model per month instead of monthly mean/combined top.
    n_paths : int
        Number of Monte Carlo simulation paths.
    seed : int | None
        Random seed for reproducibility (None leaves RNG unseeded).
    y_min, y_max : float | None
        Optional axis limits.
    extremity : float | str
        Global scaling of projection aggressiveness. >1 amplifies drift, volatility,
        jump frequency & size; <1 dampens. Accepts presets: 'mild'(0.5), 'base'(1),
        'aggressive'(1.5), 'extreme'(2), 'wild'(3). 0 yields flat continuation.
    anchor_to_september : bool
        If True, future months start at the first upcoming September (may create a
        gap). If False (default), projection starts immediately next month (no gap).
    band_level : float
        Central probability mass for the shaded band (e.g. 0.90 -> 5th to 95th).
        Must be in (0,1). Values outside are clamped to (0.01, 0.999).

    Projection Start
    ----------------
    The projection is anchored to begin at the first upcoming September
    (month=9) strictly after the last historical month. Any intervening
    months between the last observed month and that September are skipped
    in the simulated paths.

    Returns
    -------
    dict
        Keys per metric with a DataFrame containing: Mean, Median, low/high
        quantile paths (e.g. P5 / P95 when band_level=0.90).
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.dates import MonthLocator, DateFormatter

    # Resolve extremity to numeric factor
    def _resolve_ext(ext):
        if isinstance(ext, (int, float)):
            try:
                return max(0.0, float(ext))
            except Exception:
                return 1.0
        if isinstance(ext, str):
            mapping = {
                'mild': 0.5,
                'base': 1.0,
                'normal': 1.0,
                'aggressive': 1.5,
                'extreme': 2.0,
                'wild': 3.0
            }
            return mapping.get(ext.lower().strip(), 1.0)
        return 1.0
    extremity_factor = _resolve_ext(extremity)

    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    mensa_col = 'Mensa Norway'
    offline_col = 'Offline Test'
    date_col = 'Release Date'

    if date_col not in df.columns:
        print('Release Date column not found.')
        return {}

    # Parse dates
    df[date_col] = df[date_col].astype(str).str.strip().str.strip('"')
    df[date_col] = pd.to_datetime(df[date_col], format='%d.%m.%Y', errors='coerce', dayfirst=True)
    df = df.dropna(subset=[date_col])
    if df.empty:
        print('No valid dates.')
        return {}

    # Coerce metrics
    if mensa_col in df.columns:
        df[mensa_col] = pd.to_numeric(df[mensa_col], errors='coerce')
    else:
        df[mensa_col] = np.nan
    if offline_col in df.columns:
        df[offline_col] = pd.to_numeric(df[offline_col], errors='coerce')
    else:
        df[offline_col] = np.nan

    df['Month'] = df[date_col].dt.to_period('M')

    def build_monthly(col):
        if top_only:
            sub = df[df[col].notna()].copy()
            if sub.empty:
                return pd.Series(dtype=float)
            idx = sub.groupby('Month')[col].idxmax()
            top = sub.loc[idx].sort_values('Month')
            s = top.set_index('Month')[col]
        else:
            s = df.groupby('Month')[col].mean().dropna().sort_index()
        s.index = s.index.to_timestamp()
        return s

    def build_average():
        # User request: do NOT use monthly average; instead select the top IQ
        # per month (based on combined mean of Mensa & Offline for each row).
        temp = df[[mensa_col, offline_col, 'Month']].copy()
        temp['combined'] = temp[[mensa_col, offline_col]].mean(axis=1, skipna=True)
        temp = temp.dropna(subset=['combined'])
        if temp.empty:
            return pd.Series(dtype=float)
        # idx of max combined per month
        idx = temp.groupby('Month')['combined'].idxmax()
        top_rows = temp.loc[idx].sort_values('Month')
        s = top_rows.set_index('Month')['combined']
        s.index = s.index.to_timestamp()
        return s

    source = (score_source or 'average').strip().lower()
    if source not in ('average','mensa','offline','both'):
        source = 'average'

    monthly_series = {}
    if source in ('average','mensa','offline'):
        if source == 'average':
            monthly_series['Average'] = build_average()
        elif source == 'mensa':
            monthly_series['Mensa'] = build_monthly(mensa_col)
        else:
            monthly_series['Offline'] = build_monthly(offline_col)
    else:  # both
        monthly_series['Mensa'] = build_monthly(mensa_col)
        monthly_series['Offline'] = build_monthly(offline_col)

    # Remove empties
    monthly_series = {k:v for k,v in monthly_series.items() if not v.empty}
    if not monthly_series:
        print('No monthly data to simulate.')
        return {}

    if seed is not None:
        np.random.seed(seed)

    # Sanitize band level
    if not isinstance(band_level, (int, float)):
        band_level = 0.90
    band_level = max(0.01, min(0.999, float(band_level)))
    tail = (1 - band_level) / 2.0
    low_pct = tail * 100
    high_pct = (1 - tail) * 100

    months_ahead = int(max(0, months_ahead))
    if months_ahead == 0:
        print('months_ahead=0, nothing to project.')
        return {}

    results = {}

    n_plots = len(monthly_series)
    fig, axes = plt.subplots(1, n_plots, figsize=(11*n_plots, 6), squeeze=False)

    for ax, (label, series) in zip(axes[0], monthly_series.items()):
        # Parameter estimation from differences
        diffs = series.diff().dropna()
        if len(diffs) < 2:
            print(f'Not enough points for {label}.')
            continue
        mu_hat = diffs.mean()
        sigma_hat = diffs.std(ddof=1)
        # Jump detection: outliers beyond mean +/- 2*std
        if sigma_hat == 0:
            lam_hat = 0.0
            jump_mean = 0.0
            jump_std = 0.0
        else:
            jump_mask = (diffs - mu_hat).abs() > 2 * sigma_hat
            n_jump = jump_mask.sum()
            lam_hat = n_jump / len(diffs) if n_jump > 0 else 0.02  # fallback small intensity
            if n_jump > 0:
                jump_sizes = diffs[jump_mask]
                jump_mean = jump_sizes.mean()
                jump_std = max(1e-6, jump_sizes.std(ddof=1))
            else:
                jump_mean = 5.0  # heuristic upward breakthrough
                jump_std = 2.0

        # Apply extremity scaling to parameters
        if extremity_factor == 0:
            mu_hat = 0.0
            sigma_hat = 0.0
            lam_hat = 0.0
            jump_mean = 0.0
            jump_std = 0.0
        else:
            mu_hat *= extremity_factor
            sigma_hat *= extremity_factor
            # Increase jump intensity non-linearly while keeping <=1
            lam_hat = 1 - (1 - min(lam_hat, 0.999))**extremity_factor
            jump_mean *= extremity_factor
            jump_std *= extremity_factor

        start_val = series.iloc[-1]
        steps = months_ahead
        paths = np.zeros((steps+1, n_paths))
        paths[0,:] = start_val
        for t in range(1, steps+1):
            noise = sigma_hat * np.random.randn(n_paths)
            jumps = np.zeros(n_paths)
            if lam_hat > 0:
                jump_events = np.random.rand(n_paths) < lam_hat
                if jump_events.any():
                    jumps[jump_events] = np.random.normal(jump_mean, jump_std, jump_events.sum())
            paths[t,:] = paths[t-1,:] + mu_hat + noise + jumps

        # Build future date index (optionally anchored) and ensure no visible gap
        last_period = series.index[-1].to_period('M')
        if anchor_to_september:
            anchor_month = 9  # September
            if last_period.month < anchor_month:
                start_period = pd.Period(year=last_period.year, month=anchor_month, freq='M')
            else:
                start_period = pd.Period(year=last_period.year + 1, month=anchor_month, freq='M')
            # Include intermediate simulated months to visually bridge the gap
            bridge_periods = []
            cur = last_period + 1
            while cur < start_period:
                bridge_periods.append(cur)
                cur += 1
            future_periods = bridge_periods + [start_period + i for i in range(0, steps)]
        else:
            # Continuous projection starting immediately next month
            future_periods = [last_period + i for i in range(1, steps + 1)]
        future_index = pd.PeriodIndex(future_periods, freq='M').to_timestamp()
        full_index = series.index.tolist() + future_index.tolist()

        # Stats
        mean_path = paths.mean(axis=1)
        median_path = np.median(paths, axis=1)
        p_low = np.percentile(paths, low_pct, axis=1)
        p_high = np.percentile(paths, high_pct, axis=1)

        stats_df = pd.DataFrame({
            'Mean': mean_path,
            'Median': median_path,
            f'P{int(round(low_pct))}': p_low,
            f'P{int(round(high_pct))}': p_high,
            'Low': p_low,
            'High': p_high
        }, index=[series.index[-1]] + list(future_index))
        results[label] = stats_df

        # Plot historical
        ax.plot(series.index, series.values, color='black', linewidth=2, label=f'{label} (historical)')
        # Build extended time index including last historical point for seamless connection
        extended_index = [series.index[-1]] + list(future_index)
        # Plot sample paths (subset for clarity) including starting point
        sample = min(40, n_paths)
        for i in range(sample):
            ax.plot(extended_index, paths[:, i], color='red', alpha=0.10, linewidth=1)
        # Mean path (continuous)
        ax.plot(extended_index, mean_path, color='tab:orange', linewidth=2, label='Mean projection')
        # Median path (continuous, dashed)
        ax.plot(extended_index, median_path, color='tab:blue', linewidth=2, linestyle='--', label='Median projection')
        # Confidence band (continuous)
        ax.fill_between(extended_index, p_low, p_high, color='tab:orange', alpha=0.15,
                        label=f'{int(round(band_level*100))}% band')

        ax.set_title(f'Jump-Diffusion Projection — {label} (+{months_ahead} mo)')
        ax.set_xlabel('Month')
        ax.set_ylabel('IQ')
        if (y_min is not None) or (y_max is not None):
            bottom, top = y_min, y_max
            if (y_min is not None) and (y_max is not None) and y_min >= y_max:
                bottom, top = y_max, y_min
            ax.set_ylim(bottom=bottom, top=top)
        ax.grid(True, linestyle='--', alpha=0.5)
        n_all = len(series) + steps
        ax.xaxis.set_major_locator(MonthLocator(interval=max(1, n_all // 12)))
        ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        ax.legend(frameon=False)

    plt.tight_layout()
    plt.show()

    return results

if __name__ == "__main__":
    csv_path = "rank-by-test-source (2).csv"
 
    plot_iq_scores(csv_path, score_source="mensa")
    plot_iq_scores(csv_path, score_source="offline")
    plotGaussian(csv_path, score_source='mensa')
    plotGaussian(csv_path, score_source='offline')
    plotTimeScale(
        path=csv_path,
        top_only=True,
        fit_degree=1,
        y_min=50,
        y_max=160,
        start_date=None,
        end_date="30.10.2026",
        score_source='both'
    )
    plotProjection(
        path=csv_path,
        months_ahead=12,
        top_only=True,
        fit_degree=1,
        y_min=50,
        y_max=200,
        score_source='both'
    )
    alternativeProjection()
    jumpDiffusion(
        path=csv_path,
        score_source='mensa',
        months_ahead=12,
        top_only=True,
        n_paths=100,
        seed=0,
        y_min=50,
        y_max=190,
        extremity=0.5,
        band_level=0.70
    )
    jumpDiffusion(
        path=csv_path,
        score_source='offline',
        months_ahead=12,
        top_only=True,
        n_paths=100,
        seed=0,
        y_min=50,
        y_max=190,
        extremity=0.5,
        band_level=0.70
    )