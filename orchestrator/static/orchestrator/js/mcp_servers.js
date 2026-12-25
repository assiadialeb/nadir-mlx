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
    const signIns = [...document.querySelectorAll('[data-sign-in]')];
    const opened = new URLSearchParams(globalThis.location.search).get('open');
    const asked = signIns.find((card) => card.dataset.signIn === opened);
    if (opened) globalThis.history.replaceState(null, '', globalThis.location.pathname);
    // A browser can block it: the button stays there.
    if (asked) globalThis.open(asked.querySelector('a').href, '_blank', 'noopener,noreferrer');
    async function follow() {
        const answer = await fetch('/tools/sign-ins/', { cache: 'no-store' }).then((reply) => reply.json()).catch(() => null);
        const over = answer && signIns.find((card) => !answer.waiting.includes(card.dataset.signIn));
        if (over) globalThis.location.assign(`/tools/?show=${over.dataset.signIn}`);
        else setTimeout(follow, 2000);
    }
    if (signIns.length) setTimeout(follow, 2000);
    document.querySelectorAll('form[data-wait]').forEach((form) => {
        form.addEventListener('submit', () => {
            const button = form.querySelector('[type=submit]');
            button.disabled = true;
            button.textContent = form.dataset.wait;
        });
    });
})();
