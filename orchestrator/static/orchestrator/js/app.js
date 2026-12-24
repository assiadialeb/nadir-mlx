// For every page. Copy buttons: <button data-copy="text"><span>Copy</span></button>.
(() => {
    async function copy(button) {
        const label = button.querySelector('span') ?? button;
        try {
            await navigator.clipboard.writeText(button.dataset.copy);
        } catch {
            // Refused by the browser: the text is shown, ready to be copied by hand.
            globalThis.prompt('Copy:', button.dataset.copy);
            return;
        }
        button.dataset.label ??= label.textContent;
        label.textContent = 'Copied';
        setTimeout(() => { label.textContent = button.dataset.label; }, 1500);
    }

    document.addEventListener('click', (event) => {
        const button = event.target.closest('[data-copy]');
        if (button) copy(button);
    });

    // Lists of choices that apply at once, but for the fields inside [data-waits]: they have their own button.
    document.addEventListener('change', (event) => {
        if (event.target.closest('[data-waits]')) return;
        event.target.closest('[data-auto-submit]')?.requestSubmit();
    });
})();
