// The Playground: a conversation with a model, its images, its voice. It only lives in this page.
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
    const KINDS = { IMAGE: 'image', TTS: 'speech', STT: 'transcription' }; // The others chat.
    const HINTS = { chat: 'Message', image: 'Describe an image', speech: 'Text to say' };
    const WORK = { image: 'Making the image…', speech: 'Making the sound…', transcription: 'Listening to the file…' };

    let messages = [];
    let images = [];
    let sound = null; // The file to transcribe.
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
    const kind = () => KINDS[mode()] ?? 'chat';

    function refresh() {
        const isWriting = stopping !== null;
        const sees = mode() === 'MULTIMODAL';
        for (const part of page.querySelectorAll('[data-for]')) part.hidden = !part.dataset.for.split(' ').includes(kind());
        text.placeholder = HINTS[kind()] ?? '';
        byId('chat-send').textContent = kind() === 'transcription' ? 'Transcribe' : 'Send';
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

    // --- Skills ---

    const skills = () => [...page.querySelectorAll('#chat-skills input:checked')].map((box) => box.value);
    let lastMeasure = 0;

    function warn(node, isWarning) {
        node.classList.toggle('text-amber-700', isWarning);
        node.classList.toggle('text-slate-500', !isWarning);
    }

    async function showSkills() {
        const used = byId('chat-skills-used');
        const names = skills();
        const measure = ++lastMeasure;
        const label = `Skills in use: ${names.join(', ')}`;
        used.hidden = names.length === 0;
        used.textContent = label;
        warn(used, false);
        if (!names.length || !model.value || kind() !== 'chat') return;
        const query = new URLSearchParams([['model', model.value], ...names.map((name) => ['skill', name])]);
        const size = await fetch(`${page.dataset.skillsUrl}?${query}`).then((answer) => answer.json()).catch(() => ({}));
        // Another choice was made in the meantime.
        if (measure !== lastMeasure || (!size.tokens && !size.error)) return;
        if (size.error) {
            used.textContent = `${label}. ${size.error}`;
        } else {
            const percent = Math.round((size.tokens / size.context) * 100);
            const share = size.context ? `, ${percent < 1 ? 'less than 1' : percent}% of what this model can read` : '';
            used.textContent = `${label} · ${size.is_exact ? '' : 'about '}${size.tokens.toLocaleString('en')} tokens${share}.`;
        }
        warn(used, Boolean(size.error) || size.fits === false);
        if (size.fits === false) used.textContent += ' Too long for this model: use fewer skills, or another model.';
    }
    byId('chat-skills')?.addEventListener('change', showSkills);
    model.addEventListener('change', showSkills);

    // --- Sounds ---

    const readFile = (file) => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.addEventListener('load', () => resolve(reader.result));
        reader.addEventListener('error', () => reject(reader.error));
        reader.readAsDataURL(file);
    });

    async function chooseSound(file) {
        const most = Number(page.dataset.mostSound);
        sound = null;
        if (file.size > most) {
            note.textContent = `${file.name} is too large: ${most / 1024 / 1024} MB at most.`;
            return;
        }
        try {
            sound = { name: file.name, url: await readFile(file) };
            note.textContent = file.name;
        } catch {
            note.textContent = `${file.name} cannot be read.`;
        }
    }

    byId('chat-add-sound').addEventListener('click', () => byId('chat-sound').click());
    byId('chat-sound').addEventListener('change', async ({ target }) => {
        if (target.files.length) await chooseSound(target.files[0]);
        target.value = '';
    });

    function player(parent, url) {
        const audio = add(parent, 'audio', 'chat-sound');
        audio.controls = true;
        audio.src = url;
    }

    // --- Messages ---

    function showQuestion(message) {
        const bubble = add(list, 'div', 'chat-question');
        for (const image of message.images) add(bubble, 'img').src = image;
        if (message.text) add(bubble, 'p', '', message.text);
        if (message.sound) player(bubble, message.sound);
    }

    function measures(done) {
        const parts = [];
        if (done.seconds !== undefined) parts.push(`Took ${done.seconds} s`);
        if (done.width !== undefined) parts.push(`${done.width} × ${done.height}`);
        if (done.sound_seconds !== undefined) parts.push(`${done.sound_seconds} s of sound`);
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
        addSave(body, url, 'Save Image', 'nadir-image.png');
    }

    function addSave(body, url, label, name) {
        const save = add(body, 'a', 'btn', label);
        save.href = url;
        save.download = name;
    }

    // What a model gives at the end of its work.
    function showResult(body, event) {
        if (event.image) showImage(body, event.image);
        if (event.sound) {
            player(body, event.sound);
            addSave(body, event.sound, 'Save Sound', 'nadir-sound.wav');
        }
        if (event.transcript === '') add(body, 'p', '', 'No speech was found in this file.');
        if (event.transcript) {
            add(body, 'p', '', event.transcript);
            const copy = add(body, 'button', 'btn');
            copy.type = 'button';
            copy.dataset.copy = event.transcript;
            add(copy, 'span', '', 'Copy Text');
        }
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
            wait(work) {
                const seconds = Math.round((Date.now() - asked) / 1000);
                if (seconds) foot.textContent = `${work} ${seconds} s`;
            },
            write(event) {
                showResult(body, event);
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
        skills: skills(),
        temperature: number('chat-temperature'),
        max_tokens: number('chat-length'),
    });
    // Read when the request leaves: "Try Again" takes the options of that moment.
    const REQUESTS = {
        chat: chatRequest,
        image: (turn) => ({ prompt: turn.text, size: byId('chat-size').value, quality: byId('chat-quality').value }),
        speech: (turn) => ({ text: turn.text, voice: byId('chat-voice').value, speed: number('chat-speed') }),
        transcription: (turn) => ({ sound: turn.sound, language: byId('chat-language').value }),
    };

    function send(turn, signal) {
        return fetch(page.dataset.url, {
            method: 'POST',
            signal,
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': page.querySelector('[name=csrfmiddlewaretoken]').value,
            },
            body: JSON.stringify({ model: Number(model.value), ...REQUESTS[turn.kind](turn) }),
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
            if (WORK[turn.kind] && !event.done) view.wait(WORK[turn.kind]);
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
            if (control.signal.aborted) view.end(WORK[turn.kind] ? 'Stopped. The model still finishes this work, then it is free.' : 'Stopped');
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
        const file = kind() === 'transcription' ? sound : null;
        if (kind() === 'transcription' && !file) {
            note.textContent = 'Choose a sound file first.';
            return;
        }
        const words = file ? file.name : text.value.trim();
        if (stopping || !model.value || (!words && !pictures.length) || !optionsAreValid()) return;
        const message = { role: 'user', text: words, images: pictures, sound: file?.url };
        const turn = { kind: kind(), model: model.value, text: words, sound: file?.url };
        // The images are not part of the conversation with a chat model.
        if (turn.kind === 'chat') messages.push(message);
        for (const again of list.querySelectorAll('.chat-error button')) again.remove();
        showQuestion(message);
        images = [];
        sound = null;
        showImages();
        if (!file) text.value = '';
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
        sound = null;
        showImages();
        list.replaceChildren();
        note.textContent = '';
        refresh();
        text.focus();
    });
    globalThis.addEventListener('pagehide', () => stopping?.abort());

    refresh();
    showSkills(); // The browser can keep the choices when the page is loaded again.
    text.focus();
})();
