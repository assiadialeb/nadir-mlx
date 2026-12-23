// While a test runs: show the page again at each new step.
(() => {
    const { url } = document.currentScript.dataset;
    const signature = ({ status, phase }) => JSON.stringify([status, phase.perf_status, phase.quality_status]);
    const shown = signature(JSON.parse(document.getElementById('live-state').textContent));

    const check = async () => {
        try {
            const response = await fetch(url, { cache: 'no-store' });
            if (response.ok && signature(await response.json()) !== shown) {
                globalThis.location.reload();
                return;
            }
        } catch {
            // The server may be restarting: try again.
        }
        setTimeout(check, 3000);
    };
    setTimeout(check, 3000);
})();
