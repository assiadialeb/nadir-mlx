// The chart of the Usage page. The server gives every number ready to show.
(() => {
    const data = JSON.parse(document.getElementById('usage-data').textContent);
    const { Chart, nadirTheme } = globalThis;
    const colour = (name, alpha) => () => nadirTheme.color(name, alpha);
    const short = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 4 });

    Chart.defaults.color = nadirTheme.color('chart-text');
    const bars = (series) => ({
        label: series.name,
        data: series.values,
        shown: series.shown,
        backgroundColor: colour(`chart-${series.colour}`),
        // A line of the colour of the card between two parts of a bar.
        borderColor: colour('white'),
        borderWidth: { top: 1, bottom: 1 },
        borderRadius: 4,
        maxBarThickness: 24,
    });
    const line = (series) => ({
        label: series.name,
        data: series.values,
        shown: series.shown,
        borderColor: colour('chart-1'),
        backgroundColor: colour('chart-1', 0.1),
        pointBackgroundColor: colour('chart-1'),
        pointRadius: 0,
        pointHoverRadius: 4,
        borderWidth: 2,
        fill: true,
    });
    const datasets = data.series.map(data.adds_up ? line : bars);
    if (data.limit) {
        datasets.push({
            label: 'Budget',
            data: data.labels.map(() => data.limit.value),
            shown: data.labels.map(() => data.limit.shown),
            borderColor: colour('chart-slate'),
            borderDash: [6, 4],
            borderWidth: 1.5,
            pointRadius: 0,
            pointHoverRadius: 0,
        });
    }

    new Chart(document.getElementById('usage-chart'), {
        type: data.adds_up ? 'line' : 'bar',
        data: { labels: data.labels, datasets },
        options: {
            animation: false,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { display: false },
                tooltip: {
                    // The bars that are empty are not named.
                    filter: (item) => item.raw !== null && (item.raw !== 0 || data.series.length === 1),
                    callbacks: {
                        title: ([item]) => (item ? data.names[item.dataIndex] : ''),
                        label: (item) => ` ${item.dataset.label}: ${item.dataset.shown[item.dataIndex]}`,
                        footer: ([item]) => (item && data.series.length > 1 ? `Total: ${data.totals[item.dataIndex]}` : ''),
                    },
                },
            },
            scales: {
                x: { stacked: true, grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 14 } },
                y: {
                    stacked: !data.adds_up,
                    beginAtZero: true,
                    ticks: { maxTicksLimit: 6, callback: (value) => data.symbol + short.format(value) },
                    grid: { color: colour('chart-grid') },
                    border: { display: false },
                },
            },
        },
    });

    // A choice loads the page again: it stays where it was.
    const page = document.querySelector('.app-page');
    const place = 'nadir-usage-place';
    try {
        page.scrollTop = Number(sessionStorage.getItem(place));
        sessionStorage.removeItem(place);
        document.querySelector('form[data-auto-submit]').addEventListener('submit', () => sessionStorage.setItem(place, page.scrollTop));
    } catch {
        // No storage in this browser: the page starts at its top.
    }
})();
