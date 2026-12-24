// The “Connect an app” window: the settings follow the app and the place.
(() => {
    const byId = (id) => document.getElementById(id);
    const sheet = byId('connect-sheet');
    const form = byId('connect-form');
    const settings = byId('connect-settings');
    const { app, place, host, typed } = form.elements;
    let last = 0;

    function showHosts() {
        const hosts = (settings.firstElementChild?.dataset.hosts ?? '').split(',').filter(Boolean);
        const chosen = host.value;
        host.replaceChildren(...hosts.map((name) => new Option(name)));
        if (hosts.includes(chosen)) host.value = chosen;
        byId('connect-host').hidden = place.value !== 'network' || hosts.length < 2;
    }

    async function ask() {
        const answer = await fetch(form.action, { method: 'POST', body: new FormData(form), cache: 'no-store' })
            .catch(() => { throw new Error('Nadir-MLX does not answer. Try again.'); });
        if (answer.redirected) throw new Error('You are signed out. Reload the page.');
        if (!answer.ok) throw new Error('This model changed. Reload the page.');
        return answer.text();
    }

    async function update() {
        last += 1;
        const current = last;
        byId('connect-typed').hidden = place.value !== 'typed';
        const html = await ask().catch((error) => error);
        // The user already chose something else.
        if (current !== last) return;
        if (html instanceof Error) settings.textContent = html.message;
        else settings.innerHTML = html;
        showHosts();
    }

    function open(button) {
        for (const field of ['server', 'model', 'mode']) form.elements[field].value = button.dataset[field];
        form.elements.name.value = button.dataset.connect;
        byId('connect-name').textContent = button.dataset.connect;
        settings.replaceChildren();
        sheet.showModal();
        update();
    }

    document.addEventListener('click', (event) => {
        const button = event.target.closest('button');
        if (button && 'connect' in button.dataset) open(button);
    });
    for (const choice of [app, place, host]) choice.addEventListener('change', update);
    typed.addEventListener('input', update);
    form.addEventListener('submit', (event) => {
        event.preventDefault();
        update();
    });
})();
