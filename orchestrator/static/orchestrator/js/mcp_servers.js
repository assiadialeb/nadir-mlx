// The Tools page: the command that will run, the wait for a server, and a group of tools at once.
(() => {
    const byId = (id) => document.getElementById(id);

    byId('program-command').addEventListener('input', ({ target }) => {
        byId('program-shown').textContent = target.value || '…';
        byId('program-agreed').checked = false; // The agreement was for another command.
    });
    document.querySelectorAll('[data-group]').forEach((group) => {
        const all = group.querySelector('[data-all]');
        const tools = [...group.querySelectorAll('[name=tool]')];
        const show = () => {
            const count = tools.filter((tool) => tool.checked).length;
            all.checked = count === tools.length;
            all.indeterminate = count > 0 && !all.checked;
        };
        group.addEventListener('change', ({ target }) => {
            if (target === all) tools.forEach((tool) => { tool.checked = all.checked; });
            show();
        });
        show();
    });
    document.querySelectorAll('form[data-wait]').forEach((form) => {
        form.addEventListener('submit', () => {
            const button = form.querySelector('[type=submit]');
            button.disabled = true;
            button.textContent = form.dataset.wait;
        });
    });
})();
