// The MCP Servers page: the command that will run, and the wait for a server.
(() => {
    const byId = (id) => document.getElementById(id);

    byId('program-command').addEventListener('input', ({ target }) => {
        byId('program-shown').textContent = target.value || '…';
        byId('program-agreed').checked = false; // The agreement was for another command.
    });
    document.querySelectorAll('form[data-wait]').forEach((form) => {
        form.addEventListener('submit', () => {
            const button = form.querySelector('[type=submit]');
            button.disabled = true;
            button.textContent = form.dataset.wait;
        });
    });
})();
