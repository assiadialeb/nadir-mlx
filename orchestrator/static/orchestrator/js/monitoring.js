// The Monitoring tool page: the warning about the address, and the test of the connection.
(() => {
    const form = document.getElementById('connection-form');
    const address = form.elements.address;
    const exposed = document.getElementById('exposed');
    const button = document.getElementById('test-button');
    const result = document.getElementById('test-result');

    function isExposed(text) {
        try {
            const { protocol, hostname } = new URL(text);
            return protocol === 'http:' && !/^(localhost|127(\.\d+){3}|\[::1\])$/.test(hostname);
        } catch {
            return false;
        }
    }

    const warn = () => { exposed.hidden = !isExposed(address.value.trim()); };
    address.addEventListener('input', warn);
    warn();

    function show(text, isRight) {
        result.textContent = text;
        result.classList.toggle('text-rose-600', isRight === false);
    }

    button.addEventListener('click', async () => {
        if (!form.reportValidity()) return;
        button.disabled = true;
        show('Testing…');
        try {
            const answer = await fetch(form.dataset.test, { method: 'POST', body: new FormData(form) });
            const { message, is_right: isRight } = await answer.json();
            show(message, isRight);
        } catch {
            show('Nadir did not answer. Reload the page.', false);
        }
        button.disabled = false;
    });
})();
