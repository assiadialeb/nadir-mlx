// The charts of the benchmark history.
(() => {
    const { labels, series } = JSON.parse(document.getElementById('trends-data').textContent);
    const { Chart, nadirTheme } = globalThis;
    const line = (alpha) => () => nadirTheme.color('chart-indigo', alpha);

    Chart.defaults.color = nadirTheme.color('chart-text');
    for (const canvas of document.querySelectorAll('[data-trend]')) {
        new Chart(canvas, {
            type: 'line',
            data: {
                labels,
                datasets: [{
                    data: series[canvas.dataset.trend],
                    borderColor: line(1),
                    backgroundColor: line(0.15),
                    pointBackgroundColor: line(1),
                    pointRadius: 2.5,
                    borderWidth: 2,
                    fill: true,
                    tension: 0.25,
                    spanGaps: true,
                }],
            },
            options: {
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { beginAtZero: true, ticks: { maxTicksLimit: 4 }, grid: { color: () => nadirTheme.color('chart-grid') } },
                    x: { ticks: { maxTicksLimit: 3, maxRotation: 0 }, grid: { display: false } },
                },
            },
        });
    }
})();
