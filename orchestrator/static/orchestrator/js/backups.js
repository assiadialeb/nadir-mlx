// The Backups page: the folder picker of the Mac app, and the wait for the end of an import.
(() => {
    const byId = id => document.getElementById(id);
    const pause = delay => new Promise(resolve => setTimeout(resolve, delay));

    const picker = globalThis.webkit?.messageHandlers?.chooseFolder;
    const choose = byId('choose-folder');
    if (picker && choose) {
        choose.hidden = false;
        choose.addEventListener('click', async () => {
            const path = await picker.postMessage(null);
            if (path) byId('id_folder').value = path;
        });
    }

    byId('backup-file')?.addEventListener('change', event => event.target.form.requestSubmit());

    async function isWorking(url) {
        try {
            const answer = await fetch(url, { cache: 'no-store' });
            // Nadir is back, and asks to sign in with an account of the backup.
            if (answer.redirected || !answer.ok) return false;
            return (await answer.json()).is_working;
        } catch {
            return true; // It restarts.
        }
    }

    async function follow(box) {
        while (await isWorking(box.dataset.url)) await pause(1000);
        location.reload();
    }
    const box = document.querySelector('[data-import]');
    if (box) follow(box);
})();
