// The Settings page: fields, keys, models folder and restart.
(() => {
    const csrfToken = document.querySelector('[name=csrfmiddlewaretoken]').value;

    async function post(url) {
        const response = await fetch(url, { method: 'POST', headers: { 'X-CSRFToken': csrfToken } });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Nadir did not answer as expected.');
        return data;
    }

    const byId = id => document.getElementById(id);
    const page = byId('settings-page');

    // --- Sheets ---

    document.addEventListener('click', event => {
        const button = event.target.closest('button');
        if (!button) return;
        if (button.dataset.sheet) byId(button.dataset.sheet).showModal();
        else if ('close' in button.dataset) button.closest('dialog').close();
    });
    document.querySelector('dialog[data-open]')?.showModal();

    document.querySelectorAll('form[data-confirm]').forEach(form => {
        form.addEventListener('submit', event => {
            event.preventDefault();
            byId('confirm-title').textContent = form.dataset.title;
            byId('confirm-text').textContent = form.dataset.confirm;
            const button = byId('confirm-button');
            button.textContent = form.dataset.button;
            button.onclick = () => { button.disabled = true; form.submit(); };
            byId('confirm-sheet').showModal();
        });
    });

    // --- Fields: the Save bar shows once something changed ---

    const settingsForm = byId('settings-form');
    const showSaveBar = () => { settingsForm.hidden = false; };
    page.addEventListener('input', event => {
        if (event.target.form === settingsForm) showSaveBar();
    });
    // A field in the folded part can be refused by the browser: it must be visible.
    page.addEventListener('invalid', () => { byId('advanced').open = true; }, true);
    if (location.hash === '#advanced') byId('advanced').open = true;

    document.querySelectorAll('[data-fill]').forEach(button => {
        button.addEventListener('click', () => {
            byId(button.dataset.fill).value = button.dataset.value;
            button.remove();
            showSaveBar();
        });
    });

    // --- Keys ---

    document.querySelectorAll('[data-key-row]').forEach(row => {
        const show = row.querySelector('[data-key-show]');
        if (!show) return;
        const value = row.querySelector('[data-key-value]');
        const message = row.querySelector('[data-key-message]');
        const masked = value.textContent;

        show.addEventListener('click', async () => {
            message.textContent = '';
            if (show.textContent === 'Hide') {
                value.textContent = masked;
                show.textContent = 'Show';
                return;
            }
            try {
                value.textContent = (await post(show.dataset.url)).key;
                show.textContent = 'Hide';
            } catch (error) {
                message.textContent = error.message;
            }
        });

        row.querySelector('[data-key-copy]').addEventListener('click', async event => {
            const key = post(event.currentTarget.dataset.url).then(data => data.key);
            try {
                // Safari only allows the copy if it starts during the click.
                const text = key.then(content => new Blob([content], { type: 'text/plain' }));
                await navigator.clipboard.write([new ClipboardItem({ 'text/plain': text })]);
                message.textContent = 'Copied.';
            } catch {
                try {
                    value.textContent = await key;
                    show.textContent = 'Hide';
                    message.textContent = 'Select the key and copy it.';
                } catch (error) {
                    message.textContent = error.message;
                }
            }
        });
    });

    document.querySelectorAll('[data-copy-row]').forEach(row => {
        const message = row.querySelector('[data-copy-message]');
        row.querySelector('[data-copy-text]').addEventListener('click', async () => {
            try {
                await navigator.clipboard.writeText(row.querySelector('pre').textContent);
                message.textContent = 'Copied.';
            } catch {
                message.textContent = 'Select the text and copy it.';
            }
        });
    });

    // --- Restart, and move of the models ---

    const pause = delay => new Promise(resolve => setTimeout(resolve, delay));

    async function answers(url) {
        try {
            await fetch(url, { mode: 'no-cors', cache: 'no-store' });
            return true;
        } catch {
            return false;
        }
    }

    async function followRestart(port) {
        const status = byId('restart-status');
        status.hidden = false;
        status.textContent = 'Restarting Nadir…';
        const current = `${location.origin}/login/`;
        const next = `${location.protocol}//${location.hostname}:${port}`;
        const stopBy = Date.now() + 15000;
        while (Date.now() < stopBy && await answers(current)) await pause(250);
        const startBy = Date.now() + 90000;
        while (Date.now() < startBy) {
            if (await answers(`${next}/login/`)) {
                location.href = `${next}/settings/`;
                return;
            }
            await pause(500);
        }
        status.textContent = 'Nadir did not come back. Look at its log.';
    }

    byId('restart-button')?.addEventListener('click', async event => {
        const button = event.currentTarget;
        button.disabled = true;
        try {
            const { port } = await post(button.dataset.url);
            await followRestart(port);
        } catch (error) {
            const status = byId('restart-status');
            status.hidden = false;
            status.textContent = error.message;
            button.disabled = false;
        }
    });

    async function followMove(box) {
        const bar = box.querySelector('progress');
        const text = box.querySelector('[role=status]');
        const inGB = bytes => (bytes / 1e9).toFixed(1);
        let port = location.port;
        while (true) {
            let change;
            try {
                change = await (await fetch(box.dataset.url, { cache: 'no-store' })).json();
            } catch {
                // Nadir may restart between two questions.
                return followRestart(port);
            }
            port = change.port;
            if (change.state !== 'running') {
                if (change.restarting) return followRestart(port);
                return location.reload();
            }
            if (change.total) {
                bar.max = change.total;
                bar.value = change.copied;
                text.textContent = `Moving the models: ${inGB(change.copied)} of ${inGB(change.total)} GB`;
            }
            await pause(1000);
        }
    }
    const progress = document.querySelector('[data-models-progress]');
    if (progress) followMove(progress);

    // Only in the desktop app: the macOS folder picker.
    const picker = globalThis.webkit?.messageHandlers?.chooseFolder;
    const chooseButton = byId('choose-folder');
    if (picker && chooseButton) {
        chooseButton.hidden = false;
        chooseButton.addEventListener('click', async () => {
            const path = await picker.postMessage(null);
            if (path) byId('id_folder').value = path;
        });
    }
})();
