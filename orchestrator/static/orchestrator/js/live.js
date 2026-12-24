// Pages whose lists follow what happens elsewhere: every <… data-live="name"> is kept up to date.
(() => {
    const CHECK_MS = 3000;
    const parts = (root) => new Map([...root.querySelectorAll('[data-live]')].map((part) => [part.dataset.live, part]));
    // As sent by Nadir-MLX: a script may change the page since.
    const seen = new Map([...parts(document)].map(([name, part]) => [name, part.innerHTML]));
    const isBusy = () => document.hidden || document.querySelector('dialog[open]');
    const isUsed = (part) => document.hasFocus() && part.contains(document.activeElement);

    // Choices that left their menu: they come back with it.
    const gone = new Map();

    function replace(part, fresh) {
        const value = part.value || gone.get(part);
        part.replaceChildren(...fresh.childNodes);
        gone.delete(part);
        if (!value) return;
        // A menu keeps its choice while it exists. Then it has none: the browser would choose another one.
        const isThere = [...part.options].some((option) => option.value === value);
        part.value = isThere ? value : '';
        if (!isThere) gone.set(part, value);
    }

    async function update() {
        if (isBusy()) return;
        const response = await fetch(globalThis.location.href, { cache: 'no-store' });
        if (response.redirected) {
            globalThis.location.reload(); // The session ended.
            return;
        }
        if (!response.ok) return;
        const fresh = parts(new DOMParser().parseFromString(await response.text(), 'text/html'));
        if (isBusy()) return;
        for (const [name, part] of parts(document)) {
            const html = fresh.get(name)?.innerHTML;
            if (html === undefined || html === seen.get(name) || isUsed(part)) continue;
            seen.set(name, html);
            replace(part, fresh.get(name));
        }
    }

    let updating = null;
    function check() {
        updating ??= update()
            .catch(() => {}) // Nadir-MLX restarts: the next check tells.
            .finally(() => { updating = null; });
        return updating;
    }

    setInterval(check, CHECK_MS);
    document.addEventListener('visibilitychange', check);
    // The menu of the app changed a model.
    globalThis.addEventListener('nadir:changed', async () => {
        await updating; // It may have read the former state.
        check();
    });
})();
