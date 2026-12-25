// The Other Macs page: read again when the other Mac answers, or when the code stops working.
(() => {
    const page = document.querySelector('[data-macs]');
    const started = page.dataset.macs;

    async function look() {
        try {
            const answer = await fetch(page.dataset.url, { cache: 'no-store' });
            if (answer.ok && !answer.redirected && (await answer.json()).state !== started) location.reload();
        } catch {
            // Nadir restarts: the next look says it.
        }
    }
    // Without a code nor a link that waits, nothing changes alone.
    if (started !== '::') setInterval(look, 2000);
})();
