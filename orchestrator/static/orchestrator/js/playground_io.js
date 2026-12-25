// What the Playground reads: the files of the user, the clock, and the answers of Nadir-MLX.
(() => {
    const IMAGE_SIDE = 1280; // Models make pictures smaller anyway.

    async function readImage(file) {
        const bitmap = await createImageBitmap(file);
        const scale = Math.min(1, IMAGE_SIDE / Math.max(bitmap.width, bitmap.height));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(bitmap.width * scale));
        canvas.height = Math.max(1, Math.round(bitmap.height * scale));
        const context = canvas.getContext('2d');
        context.fillStyle = '#fff'; // JPEG has no transparency.
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        return canvas.toDataURL('image/jpeg', 0.9);
    }

    function readFile(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.addEventListener('load', () => resolve(reader.result));
            reader.addEventListener('error', () => reject(reader.error));
            reader.readAsDataURL(file);
        });
    }

    // The pages of a PDF, as pictures.
    async function readPages(file, page) {
        const response = await fetch(page.dataset.pagesUrl, {
            method: 'POST',
            headers: { 'Content-Type': 'application/pdf', 'X-CSRFToken': page.querySelector('[name=csrfmiddlewaretoken]').value },
            body: file,
        });
        await check(response);
        return response.json();
    }

    // The date and the time where the user is: a model has no clock.
    function now() {
        const date = new Date();
        const local = new Date(date.getTime() - date.getTimezoneOffset() * 60_000);
        return { at: local.toISOString().slice(0, 16), zone: Intl.DateTimeFormat().resolvedOptions().timeZone };
    }

    // One JSON event per line.
    async function* events(response) {
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        let rest = '';
        for (;;) {
            const { value, done } = await reader.read();
            if (done) return;
            const lines = (rest + value).split('\n');
            rest = lines.pop();
            for (const line of lines) yield JSON.parse(line);
        }
    }

    async function check(response) {
        if (response.redirected) throw new Error('You are signed out. Reload the page.');
        if (response.ok) return;
        const refusal = await response.json().catch(() => ({}));
        throw new Error(refusal.error || 'Nadir-MLX did not answer as expected. Reload the page.');
    }

    globalThis.playgroundIO = { readImage, readFile, readPages, now, events, check };
})();
