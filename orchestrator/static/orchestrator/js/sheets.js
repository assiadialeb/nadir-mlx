// Windows above a page: <button data-sheet="id">, <button data-close>, and forms that ask first.
(() => {
    const byId = id => document.getElementById(id);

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
})();
