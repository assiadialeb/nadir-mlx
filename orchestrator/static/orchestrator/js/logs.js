// The log of a model: follows the file, and stays where the reader is.
(() => {
    const REFRESH_MS = 5000;
    const text = document.getElementById('log-text');
    const status = document.getElementById('log-status');
    const isAtEnd = () => text.scrollHeight - text.clientHeight - text.scrollTop < 50;
    const goToEnd = () => { text.scrollTop = text.scrollHeight; };
    const isSelecting = () => {
        const selection = globalThis.getSelection();
        return !selection.isCollapsed && text.contains(selection.anchorNode);
    };

    async function refresh() {
        try {
            const response = await fetch(globalThis.location.pathname, {
                cache: 'no-store', headers: { 'X-Requested-With': 'XMLHttpRequest' },
            });
            if (response.redirected) {
                globalThis.location.reload(); // The session ended.
                return;
            }
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const { logs } = await response.json();
            const follow = isAtEnd();
            if (logs !== text.textContent && !isSelecting()) {
                text.textContent = logs;
                if (follow) goToEnd();
            }
            status.textContent = 'Updates by itself';
        } catch {
            status.textContent = 'Nadir-MLX does not answer. Trying again…';
        }
    }

    document.getElementById('log-refresh').addEventListener('click', refresh);
    // Before the listener of app.js, which copies this text.
    document.getElementById('log-copy').addEventListener('click', ({ currentTarget }) => {
        currentTarget.dataset.copy = text.textContent;
    });
    setInterval(() => { if (!document.hidden) refresh(); }, REFRESH_MS);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
    goToEnd();
})();
