// The Playground: a conversation with a model, or its images. It only lives in this page.
(() => {
    const byId = (id) => document.getElementById(id);
    const page = byId('playground');
    const log = byId('chat-log');
    const list = byId('chat-messages');
    const model = byId('chat-model');
    const text = byId('chat-text');
    const note = byId('chat-note');
    const MOST_IMAGES = Number(page.dataset.mostImages);
    const IMAGE_SIDE = 1280; // Models make pictures smaller anyway.
    const DRAW_MS = 80;
    const STOPPED = { chat: 'Stopped', image: 'Stopped. The model still finishes this image, then it is free.' };

    let messages = [];
    let images = [];
    let stopping = null; // Set while an answer is being written.

    function add(parent, name, className, content) {
        const node = document.createElement(name);
        if (className) node.className = className;
        if (content !== undefined) node.textContent = content;
        parent.append(node);
        return node;
    }

    const isAtBottom = () => log.scrollHeight - log.scrollTop - log.clientHeight < 60;
    const goToBottom = () => { log.scrollTop = log.scrollHeight; };

    // --- What can be used now ---

    const mode = () => model.selectedOptions[0]?.dataset.mode;
    const kind = () => (mode() === 'IMAGE' ? 'image' : 'chat');

    function refresh() {
        const isWriting = stopping !== null;
        const sees = mode() === 'MULTIMODAL';
        for (const part of page.querySelectorAll('[data-for]')) part.hidden = part.dataset.for !== kind();
        text.placeholder = kind() === 'image' ? 'Describe an image' : 'Message';
        byId('chat-add-image').hidden = !sees;
        byId('chat-stop').hidden = !isWriting;
        byId('chat-send').hidden = isWriting;
        byId('chat-send').disabled = !model.value;
        byId('chat-hint').hidden = list.children.length > 0 || !model.value;
        byId('chat-images').hidden = !sees;
    }
    model.addEventListener('change', refresh);
    // The list of models follows what happens elsewhere: see live.js.
    new MutationObserver(refresh).observe(model, { childList: true });

    byId('chat-options-button').addEventListener('click', ({ currentTarget }) => {
        const options = byId('chat-options');
        options.hidden = !options.hidden;
        currentTarget.setAttribute('aria-expanded', String(!options.hidden));
    });

    // --- Pictures ---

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

    function showImages() {
        const holder = byId('chat-images');
        holder.replaceChildren();
        images.forEach((image, index) => {
            const button = add(holder, 'button', 'chat-thumb');
            button.type = 'button';
            button.title = 'Remove this picture';
            button.setAttribute('aria-label', `Remove picture ${index + 1}`);
            add(button, 'img').src = image;
            button.addEventListener('click', () => {
                images.splice(index, 1);
                showImages();
            });
        });
    }

    async function addImages(files) {
        note.textContent = '';
        const used = messages.reduce((count, message) => count + (message.images?.length ?? 0), images.length);
        const room = Math.max(0, MOST_IMAGES - used);
        if (files.length > room) note.textContent = `A conversation can hold ${MOST_IMAGES} pictures.`;
        for (const file of [...files].slice(0, room)) {
            try {
                images.push(await readImage(file));
            } catch {
                note.textContent = `${file.name} is not a picture that can be read.`;
            }
        }
        showImages();
    }

    byId('chat-add-image').addEventListener('click', () => byId('chat-file').click());
    byId('chat-file').addEventListener('change', async ({ target }) => {
        await addImages(target.files);
        target.value = ''; // The same file can be chosen again.
        text.focus();
    });
    text.addEventListener('paste', (event) => {
        const files = [...event.clipboardData.files].filter((file) => file.type.startsWith('image/'));
        if (!files.length || byId('chat-add-image').hidden) return;
        event.preventDefault();
        addImages(files);
    });

    // --- Messages ---

    function showQuestion(message) {
        const bubble = add(list, 'div', 'chat-question');
        for (const image of message.images) add(bubble, 'img').src = image;
        if (message.text) add(bubble, 'p', '', message.text);
    }

    function measures(done) {
        const parts = [];
        if (done.seconds !== undefined) parts.push(`${done.seconds} s`, `${done.width} × ${done.height}`);
        if (done.first_token_ms !== undefined) parts.push(`First token ${(done.first_token_ms / 1000).toFixed(2)} s`);
        if (done.tokens_per_second !== undefined) parts.push(`${done.tokens_per_second} tokens/s`);
        if (done.tokens !== undefined) parts.push(`${done.tokens} tokens`);
        if (done.reused_tokens !== undefined) parts.push(`${done.reused_tokens} of ${done.prompt_tokens} prompt tokens reused`);
        if (done.is_cut) parts.push('cut at the maximum length');
        return parts.join(' · ');
    }

    function showImage(body, url) {
        const image = add(body, 'img', 'chat-made');
        image.src = url;
        image.alt = 'Image made by the model';
        image.addEventListener('load', goToBottom);
        const save = add(body, 'a', 'btn', 'Save Image');
        save.href = url;
        save.download = 'nadir-image.png';
    }

    // The place of one answer: it is drawn again as the model writes.
    function answerView(name) {
        const node = add(list, 'article', 'chat-answer');
        add(node, 'p', 'chat-author', name);
        const thoughts = add(node, 'details', 'chat-thoughts');
        thoughts.hidden = true;
        const summary = add(thoughts, 'summary', '', 'Thinking…');
        const thought = add(thoughts, 'p');
        const body = add(node, 'div', 'chat-text');
        const foot = add(node, 'p', 'chat-measures', 'Waiting for the model…');
        const answer = { text: '', thought: '' };
        const asked = Date.now();
        let timer = null;

        function draw() {
            clearTimeout(timer);
            timer = null;
            const follow = isAtBottom();
            thoughts.hidden = !answer.thought.trim();
            thought.textContent = answer.thought.trim();
            summary.textContent = answer.text ? 'Reasoning' : 'Thinking…';
            if (answer.text) body.replaceChildren(...globalThis.renderMarkdown(answer.text));
            if (follow) goToBottom();
        }

        return {
            answer,
            wait() {
                const seconds = Math.round((Date.now() - asked) / 1000);
                if (seconds) foot.textContent = `Making the image… ${seconds} s`;
            },
            write(event) {
                if (event.image) showImage(body, event.image);
                answer.text += event.text ?? '';
                answer.thought += event.thought ?? '';
                if (event.text || event.thought) foot.textContent = '';
                timer ??= setTimeout(draw, DRAW_MS);
            },
            end(message) {
                draw();
                summary.textContent = 'Reasoning';
                foot.textContent = message;
                if (isAtBottom()) goToBottom();
            },
            fail(reason, turn) {
                this.end('');
                foot.remove();
                const alert = add(node, 'div', 'chat-error');
                alert.setAttribute('role', 'alert');
                add(alert, 'p', '', reason);
                const again = add(alert, 'button', 'btn', 'Try Again');
                again.type = 'button';
                again.addEventListener('click', () => {
                    if (stopping) return;
                    node.remove();
                    // Another chat model can take over, but not a model of another kind.
                    if (kind() !== turn.kind) model.value = turn.model;
                    ask(turn);
                });
                goToBottom();
            },
        };
    }

    // --- The exchange with Nadir-MLX ---

    const number = (id) => (byId(id).value === '' ? null : byId(id).valueAsNumber);

    const chatRequest = () => ({
        messages: messages.map(({ role, text: words, images: pictures }) => ({ role, text: words, images: pictures })),
        system: byId('chat-system').value,
        temperature: number('chat-temperature'),
        max_tokens: number('chat-length'),
    });
    const imageRequest = (prompt) => ({ prompt, size: byId('chat-size').value, quality: byId('chat-quality').value });

    function send(turn, signal) {
        return fetch(page.dataset.url, {
            method: 'POST',
            signal,
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': page.querySelector('[name=csrfmiddlewaretoken]').value,
            },
            body: JSON.stringify({
                model: Number(model.value),
                ...(turn.kind === 'image' ? imageRequest(turn.text) : chatRequest()),
            }),
        });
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

    async function receive(turn, view, signal) {
        const response = await send(turn, signal);
        if (response.redirected) throw new Error('You are signed out. Reload the page.');
        if (!response.ok) {
            const refusal = await response.json().catch(() => ({}));
            throw new Error(refusal.error || 'Nadir-MLX did not answer as expected. Reload the page.');
        }
        for await (const event of events(response)) {
            if (event.error) throw new Error(event.error);
            if (turn.kind === 'image' && !event.done) view.wait();
            else view.write(event);
            if (event.done) return measures(event.done);
        }
        throw new Error('The answer stopped before its end.');
    }

    async function ask(turn) {
        const conversation = messages;
        const view = answerView(model.selectedOptions[0]?.dataset.name ?? 'No model');
        const control = new AbortController();
        stopping = control;
        refresh();
        goToBottom();
        try {
            view.end(await receive(turn, view, control.signal));
        } catch (error) {
            if (control.signal.aborted) view.end(STOPPED[turn.kind]);
            // The browser gives its own words when Nadir-MLX is closed.
            else view.fail(error instanceof TypeError ? 'Nadir-MLX does not answer. Is it still running?' : error.message, turn);
            if (!control.signal.aborted) return;
        } finally {
            if (stopping === control) stopping = null;
            refresh();
        }
        if (view.answer.text) conversation.push({ role: 'assistant', text: view.answer.text });
    }

    // --- The form ---

    function fit() {
        text.style.height = 'auto';
        text.style.height = `${Math.min(text.scrollHeight, 200)}px`;
    }
    text.addEventListener('input', fit);
    text.addEventListener('keydown', (event) => {
        // Enter also ends a word being composed, in Japanese for example.
        if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
        event.preventDefault();
        byId('chat-form').requestSubmit();
    });

    function optionsAreValid() {
        const wrong = [...byId('chat-options').querySelectorAll('input')].find((field) => !field.closest('[hidden][data-for]') && !field.checkValidity());
        if (!wrong) return true;
        if (byId('chat-options').hidden) byId('chat-options-button').click();
        wrong.reportValidity();
        return false;
    }

    byId('chat-form').addEventListener('submit', (event) => {
        event.preventDefault();
        const pictures = byId('chat-add-image').hidden ? [] : images;
        const words = text.value.trim();
        if (stopping || !model.value || (!words && !pictures.length) || !optionsAreValid()) return;
        const message = { role: 'user', text: words, images: pictures };
        const turn = { kind: kind(), model: model.value, text: words };
        // The images are not part of the conversation with a chat model.
        if (turn.kind === 'chat') messages.push(message);
        for (const again of list.querySelectorAll('.chat-error button')) again.remove();
        showQuestion(message);
        images = [];
        showImages();
        text.value = '';
        note.textContent = '';
        fit();
        ask(turn);
    });

    byId('chat-stop').addEventListener('click', () => stopping?.abort());
    byId('chat-new').addEventListener('click', () => {
        stopping?.abort();
        stopping = null;
        messages = [];
        images = [];
        showImages();
        list.replaceChildren();
        note.textContent = '';
        refresh();
        text.focus();
    });
    globalThis.addEventListener('pagehide', () => stopping?.abort());

    refresh();
    text.focus();
})();
