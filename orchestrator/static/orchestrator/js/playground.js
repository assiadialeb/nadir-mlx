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
    let reading = null; // Set while an answer is read aloud.
    let places = new Map(); // Where each question is shown.
    let gaveUp = false; // A summary failed: the next one is for the user to ask.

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
    const tools = byId('chat-tools'); // Only there for an administrator.
    const knowsTools = () => 'tools' in (model.selectedOptions[0]?.dataset ?? {});
    const servers = () => (tools && knowsTools() ? [...tools.querySelectorAll(':checked')].map((box) => box.value) : []);

    /** The choice of the menu, as Nadir-MLX reads it: "12", or "12:qwen-code" for a specialized model. */
    function asked(choice) {
        const [id, ...name] = choice.split(':');
        return { model: Number(id), special: name.join(':') };
    }

    function showSummaryChoices(isWriting) {
        const hasLimit = 'limit' in (model.selectedOptions[0]?.dataset ?? {});
        byId('chat-summarize').disabled = isWriting || !model.value || messages.length === 0;
        byId('chat-auto-summary').disabled = !hasLimit;
        byId('chat-no-limit').hidden = hasLimit || !model.value;
    }

    const ownVoices = () => model.selectedOptions[0]?.dataset.voices;
    const voiceChoice = byId('chat-voice');
    const voiceGroups = [...voiceChoice.querySelectorAll('optgroup')];

    /** Only the voices of the chosen model. The speed is only for Kokoro. */
    function showVoices() {
        const chosen = voiceChoice.value;
        const groups = voiceGroups.filter((group) => group.dataset.voices === ownVoices());
        voiceChoice.replaceChildren(voiceChoice.options[0], ...groups);
        voiceChoice.value = chosen;
        if (voiceChoice.selectedIndex < 0) voiceChoice.value = '';
        byId('chat-speed-row').hidden = ownVoices() !== undefined;
    }

    function refresh() {
        const isWriting = stopping !== null;
        const sees = mode() === 'MULTIMODAL';
        for (const part of page.querySelectorAll('[data-for]')) part.hidden = !part.dataset.for.split(' ').includes(kind());
        text.placeholder = HINTS[kind()] ?? '';
        if (kind() === 'speech') showVoices();
        byId('chat-send').textContent = kind() === 'transcription' ? 'Transcribe' : 'Send';
        byId('chat-add-image').hidden = !sees;
        byId('chat-stop').hidden = !isWriting;
        byId('chat-send').hidden = isWriting;
        showSummaryChoices(isWriting);
        byId('chat-send').disabled = !model.value;
        byId('chat-model-gone').hidden = Boolean(model.value) || ![...model.options].some((option) => option.value);
        byId('chat-hint').hidden = list.children.length > 0 || !model.value;
        byId('chat-images').hidden = !sees;
        for (const button of list.querySelectorAll('.chat-read')) showReader(button);
        if (!tools) return;
        tools.disabled = !knowsTools();
        byId('chat-tools-problem').hidden = knowsTools() || !model.value;
        byId('chat-tools-used').hidden = servers().length === 0;
        byId('chat-tools-used').textContent = `Tools in use: ${[...tools.querySelectorAll(':checked')].map((box) => box.labels[0].textContent).join(', ')}`;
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

    function sizeOfSkills(size) {
        if (size.error) return `. ${size.error}`;
        const percent = Math.round((size.tokens / size.context) * 100);
        const share = size.context ? `, ${percent < 1 ? 'less than 1' : percent}% of what this model can read` : '';
        return ` · ${size.is_exact ? '' : 'about '}${size.tokens.toLocaleString('en')} tokens${share}.`;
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
        const query = new URLSearchParams([['model', asked(model.value).model], ...names.map((name) => ['skill', name])]);
        const size = await fetch(`${page.dataset.skillsUrl}?${query}`).then((answer) => answer.json()).catch(() => ({}));
        // Another choice was made in the meantime.
        if (measure !== lastMeasure || (!size.tokens && !size.error)) return;
        used.textContent = label + sizeOfSkills(size);
        warn(used, Boolean(size.error) || size.fits === false);
        if (size.fits === false) used.textContent += ' Too long for this model: use fewer skills, or another model.';
    }
    byId('chat-skills')?.addEventListener('change', showSkills);
    model.addEventListener('change', showSkills);

    // --- The options, kept from one visit to the next ---

    const OPTIONS = `nadir-playground-${page.dataset.user}`;
    const options = [...byId('chat-options').querySelectorAll('input, select, textarea')];
    // A box goes with its group: a skill and a server can have the same name.
    const optionName = (field) => (field.type === 'checkbox' ? `${field.closest('[id]').id}:${field.value}` : field.id);

    function keepOptions() {
        const values = options.map((field) => [optionName(field), field.type === 'checkbox' ? field.checked : field.value]);
        try {
            localStorage.setItem(OPTIONS, JSON.stringify(Object.fromEntries(values)));
        } catch {
            // The choices last as long as the page.
        }
    }

    function restoreOptions() {
        let kept;
        try {
            kept = JSON.parse(localStorage.getItem(OPTIONS)) ?? {};
        } catch {
            return;
        }
        for (const field of options) {
            const value = kept[optionName(field)];
            if (value === undefined) continue; // An option that is new.
            // The former default was kept as a choice. Empty means the same, or the choice of a specialized model.
            if (field.id === 'chat-length' && value === '2048') continue;
            if (field.type === 'checkbox') field.checked = value === true;
            else if (typeof value === 'string') restoreValue(field, value);
        }
    }

    function restoreValue(field, value) {
        const before = field.value;
        field.value = value;
        // A choice that is no longer in the list, or a number that is not valid.
        if (field.value !== value || !field.checkValidity()) field.value = before;
    }
    byId('chat-options').addEventListener('input', () => {
        keepOptions();
        refresh();
    });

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

    // --- Reading aloud ---

    // The voice that speaks: one that is running first, or one that wakes up.
    function voice() {
        const voices = [...model.options].filter((option) => option.dataset.mode === 'TTS');
        return voices.find((option) => !('asleep' in option.dataset || 'waking' in option.dataset)) ?? voices[0];
    }

    function showReader(button) {
        const isReading = reading?.button === button;
        button.hidden = !voice() && !isReading;
        button.dataset.state = isReading ? reading.state : 'ready';
        button.title = isReading ? 'Stop Reading' : 'Read Aloud';
        button.setAttribute('aria-label', button.title);
    }

    function stopReading() {
        const last = reading;
        reading = null;
        last?.control.abort();
        if (last) showReader(last.button);
    }

    async function makeSound(speaker, words, signal) {
        const response = await post({ model: Number(speaker), text: words, voice: '', speed: null }, signal);
        await check(response);
        for await (const event of events(response)) {
            if (event.error) throw new Error(event.error);
            if (event.sound) return event.sound;
        }
        throw new Error('The sound stopped before its end.');
    }

    async function read(button, parts) {
        const mine = { button, control: new AbortController(), state: 'waiting' };
        const { signal } = mine.control;
        const speaker = voice().value;
        stopReading();
        reading = mine;
        note.textContent = '';
        showReader(button);
        try {
            await globalThis.readAloud(parts, (words) => makeSound(speaker, words, signal), signal, () => {
                mine.state = 'reading';
                showReader(button);
            });
        } catch (error) {
            if (!signal.aborted) note.textContent = `This answer cannot be read aloud. ${failure(error)}`;
        }
        if (reading === mine) stopReading();
    }

    function addReader(parent, shown) {
        const parts = globalThis.speechParts(shown);
        if (!parts.length) return;
        const button = byId('chat-read').content.firstElementChild.cloneNode(true);
        button.addEventListener('click', () => {
            if (reading?.button === button) stopReading();
            else read(button, parts);
        });
        parent.append(button);
        showReader(button);
    }

    // --- Messages ---

    function showQuestion(message) {
        const bubble = add(list, 'div', 'chat-question');
        for (const image of message.images) add(bubble, 'img').src = image;
        if (message.text) add(bubble, 'p', '', message.text);
        if (message.sound) player(bubble, message.sound);
        places.set(message, bubble);
    }

    // Each measure is only shown when it is known.
    const MEASURES = {
        seconds: (done) => `Took ${done.seconds} s`,
        width: (done) => `${done.width} × ${done.height}`,
        sound_seconds: (done) => `${done.sound_seconds} s of sound`,
        first_token_ms: (done) => `First token ${(done.first_token_ms / 1000).toFixed(2)} s`,
        tokens_per_second: (done) => `${done.tokens_per_second} tokens/s`,
        tokens: (done) => `${done.tokens} tokens`,
        reused_tokens: (done) => `${done.reused_tokens} of ${done.prompt_tokens} prompt tokens reused`,
    };

    function measures(done) {
        const parts = Object.keys(MEASURES).filter((name) => done[name] !== undefined).map((name) => MEASURES[name](done));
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

    /** Another chat model can take over, but not a model of another kind. Never without a choice of the user. */
    function canGoOn(turn) {
        if (model.value && kind() !== turn.kind) model.value = turn.model;
        refresh();
        if (!model.value) model.focus();
        return Boolean(model.value);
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
            node,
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
                const follow = isAtBottom();
                if (answer.text) addReader(node, body.childNodes);
                if (follow) goToBottom();
            },
            fail(reason, turn) {
                this.end('');
                foot.remove();
                const alert = add(node, 'div', 'chat-error');
                alert.setAttribute('role', 'alert');
                const words = add(alert, 'div', '');
                add(words, 'p', '', reason);
                if (turn.refused) add(words, 'p', '', 'This question is not sent with the next ones.');
                const again = add(alert, 'button', 'btn', 'Try Again');
                again.type = 'button';
                again.addEventListener('click', () => {
                    if (stopping || !canGoOn(turn)) return;
                    if (node.contains(reading?.button ?? null)) stopReading();
                    node.remove();
                    note.textContent = '';
                    ask(turn);
                });
                goToBottom();
            },
        };
    }

    // --- Tools ---

    // Do what the model asks, once the user agrees. Gives what the model must know of it, and if it failed.
    async function act(parent, call, turn, signal) {
        const box = add(parent, 'details', 'chat-call');
        const summary = add(box, 'summary');
        add(summary, 'span', 'font-semibold', call.name);
        if (call.about) add(summary, 'span', '', call.about);
        const state = add(summary, 'span', 'text-slate-500');
        if (call.what) add(box, 'p', '', call.what);
        add(box, 'pre', '', shown(call.arguments));

        function end(words, text, isWrong = false) {
            state.textContent = words;
            box.open = isWrong;
            add(box, 'pre', '', shown(text));
            goToBottom();
            return { text, failed: isWrong };
        }
        const stopped = () => end('Stopped', 'The user stopped before the end of this action.');

        if (signal.aborted) return stopped();
        if (call.is_off) return end('Not done: it failed too often', 'This tool is off until the next question of the user. Answer now without it.', true);
        if (call.asks) {
            box.open = true;
            state.textContent = 'Waiting for you';
            const choice = await agreement(box, call, signal);
            if (choice === 'stop') return stopped();
            if (choice === 'refuse') return end('Refused', 'The user refused this action. Do not try it again.');
        }
        state.textContent = 'In progress…';
        return carryOut(call, turn, signal, end);
    }

    async function carryOut(call, turn, signal, end) {
        try {
            const result = await run(call, turn, signal);
            return end(result.error ? `Failed: ${result.error}` : 'Done', result.text, Boolean(result.error));
        } catch (error) {
            if (signal.aborted) return end('Stopped. An action that has started still ends.', 'The user stopped before the end of this action.');
            const reason = error instanceof TypeError ? 'Nadir-MLX does not answer.' : error.message;
            return end(`Failed: ${reason}`, reason, true);
        }
    }

    function shown(text) {
        try {
            return JSON.stringify(JSON.parse(text), null, 2);
        } catch {
            return text;
        }
    }

    function agreement(box, call, signal) {
        const question = add(box, 'div', 'chat-agreement');
        add(question, 'p', 'font-semibold', 'Let the model do this?');
        if (call.warning) add(question, 'p', 'text-amber-700', call.warning);
        const buttons = add(question, 'div', 'flex gap-2');
        const answer = new Promise((resolve) => {
            function choose(choice) {
                question.remove();
                resolve(choice);
            }
            for (const [label, choice, style] of [['Allow', 'allow', 'btn btn--main'], ['Refuse', 'refuse', 'btn']]) {
                const button = add(buttons, 'button', style, label);
                button.type = 'button';
                button.addEventListener('click', () => choose(choice));
            }
            signal.addEventListener('abort', () => choose('stop'), { once: true });
        });
        goToBottom();
        return answer;
    }

    async function run(call, turn, signal) {
        const response = await fetch(page.dataset.toolUrl, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRFToken': page.querySelector('[name=csrfmiddlewaretoken]').value },
            body: JSON.stringify({
                ...asked(turn.model), servers: turn.servers, name: call.name, arguments: call.arguments, agreed: call.asks,
            }),
            signal,
        });
        if (response.redirected) throw new Error('You are signed out. Reload the page.');
        const result = await response.json().catch(() => ({ error: 'Nadir-MLX did not answer as expected.' }));
        if (!response.ok) throw new Error(result.error);
        return { text: result.error ?? '', ...result };
    }

    // --- The exchange with Nadir-MLX ---

    // The date and the time where the user is: a model has no clock.
    function now() {
        const date = new Date();
        const local = new Date(date.getTime() - date.getTimezoneOffset() * 60_000);
        return { at: local.toISOString().slice(0, 16), zone: Intl.DateTimeFormat().resolvedOptions().timeZone };
    }

    const number = (id) => (byId(id).value === '' ? null : byId(id).valueAsNumber);

    const chatRequest = (turn) => ({
        messages: messages.map(({ sound: _sound, ...message }) => message),
        system: byId('chat-system').value,
        skills: skills(),
        servers: turn.servers,
        can_summarize: turn.canSummarize,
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

    function post(content, signal) {
        return fetch(page.dataset.url, {
            method: 'POST',
            signal,
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': page.querySelector('[name=csrfmiddlewaretoken]').value,
            },
            body: JSON.stringify(content),
        });
    }
    const send = (turn, signal) => post({ ...asked(turn.model), ...REQUESTS[turn.kind](turn) }, signal);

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

    async function receive(turn, view, signal) {
        const response = await send(turn, signal);
        await check(response);
        for await (const event of events(response)) {
            if (event.error) throw Object.assign(new Error(event.error), { isBlocked: event.is_blocked });
            if (WORK[turn.kind] && !event.done) view.wait(WORK[turn.kind]);
            else view.write(event);
            if (event.done || event.is_full) return event;
        }
        throw new Error('The answer stopped before its end.');
    }

    // A model could go round in circles: the user says when it goes on.
    function pause(parent, turn) {
        const box = add(parent, 'div', 'chat-agreement chat-pause');
        box.setAttribute('role', 'status');
        add(box, 'p', 'font-semibold', `The model did ${page.dataset.mostCalls} actions. Let it continue?`);
        const button = add(add(box, 'div', 'flex gap-2'), 'button', 'btn btn--main', 'Continue');
        button.type = 'button';
        button.addEventListener('click', () => {
            if (stopping || !canGoOn(turn)) return;
            box.remove();
            const message = { role: 'user', text: 'Continue.', images: [], goes_on: true, ...now() };
            const next = { kind: turn.kind, model: model.value, text: message.text, question: message };
            messages.push(message);
            showQuestion(message);
            ask(next);
        });
        goToBottom();
    }

    // A model that uses tools answers in several steps: it asks, Nadir-MLX acts, it goes on.
    async function ask(turn) {
        const conversation = messages;
        conversation.push(...(turn.refused ?? []));
        turn.refused = null;
        const control = new AbortController();
        turn.model = model.value;
        turn.servers = servers();
        turn.name = model.selectedOptions[0]?.dataset.name ?? 'No model';
        turn.canSummarize = byId('chat-auto-summary').checked && !gaveUp;
        stopping = control;
        refresh();
        let goesOn = true;
        while (goesOn) goesOn = await answer(turn, conversation, control.signal);
        if (stopping === control) stopping = null;
        refresh();
    }

    // The browser gives its own words when Nadir-MLX is closed.
    const failure = (error) => (error instanceof TypeError ? 'Nadir-MLX does not answer. Is it still running?' : error.message);
    const stopWords = (turn) => (WORK[turn.kind] ? 'Stopped. The model still finishes this work, then it is free.' : 'Stopped');

    // --- The summary of a long conversation ---

    const AUTOMATIC = 'This conversation comes close to the limit of the model.';

    async function writeSummary(turn, card, signal) {
        const response = await post({ ...asked(turn.model), ...chatRequest(turn), summarize: true }, signal);
        await check(response);
        let text = '';
        for await (const event of events(response)) {
            if (event.error) throw new Error(event.error);
            if (event.summary) return event.summary;
            if (!event.text) continue;
            const follow = isAtBottom();
            text += event.text;
            card.write(text);
            if (follow) goToBottom();
        }
        throw new Error('The summary stopped before its end.');
    }

    /** Put a summary in place of the former messages. When it fails, nothing changes. Gives whether it is done. */
    async function summarize(turn, conversation, why, signal) {
        const card = globalThis.summaryCard(list, why);
        goToBottom();
        try {
            const summary = await writeSummary(turn, card, signal);
            signal.throwIfAborted();
            const item = { role: 'summary', text: summary.text };
            conversation.splice(0, summary.count, item);
            globalThis.foldFormer(list, places.get(conversation[1]) ?? null, card);
            card.finish(item, summary.is_shortened);
            goToBottom();
            return true;
        } catch (error) {
            card.node.remove();
            // After "New Conversation", there is nothing to say.
            if (conversation === messages) {
                note.textContent = `${signal.aborted ? 'Summary stopped.' : `No summary. ${failure(error)}`} The conversation did not change.`;
            }
            return false;
        }
    }

    /** Before the question, when the conversation is too long. Gives whether to ask it now. */
    async function makeRoom(turn, view, conversation, signal) {
        turn.canSummarize = false;
        const isDone = await summarize(turn, conversation, AUTOMATIC, signal);
        if (!isDone) gaveUp = true;
        if (signal.aborted) {
            view.fail('The summary was stopped, and this question was not sent.', turn);
            return false;
        }
        if (!isDone) note.textContent += ' Nadir-MLX will not try again by itself: use Summarize.';
        view.node.remove();
        return true;
    }

    byId('chat-summarize').addEventListener('click', async () => {
        const control = new AbortController();
        note.textContent = '';
        stopping = control;
        refresh();
        const turn = { model: model.value, servers: servers() };
        if (await summarize(turn, messages, 'You asked for it.', control.signal)) gaveUp = false;
        if (stopping === control) stopping = null;
        refresh();
    });

    async function answer(turn, conversation, signal) {
        const view = answerView(turn.name);
        let calls = [];
        let isLast = false;
        goToBottom();
        try {
            const end = await receive(turn, view, signal);
            if (end.is_full) return await makeRoom(turn, view, conversation, signal);
            view.end(measures(end.done));
            calls = end.calls ?? [];
            isLast = Boolean(end.is_last);
        } catch (error) {
            if (!signal.aborted) {
                // Each question goes with the whole conversation: left there, this one would block all the next ones.
                if (error.isBlocked) turn.refused = conversation.splice(conversation.indexOf(turn.question));
                view.fail(failure(error), turn);
                return false;
            }
            view.end(stopWords(turn));
        }
        if (view.answer.text || calls.length) conversation.push({ role: 'assistant', text: view.answer.text, calls });
        for (const call of calls) {
            conversation.push({ role: 'tool', id: call.id, name: call.name, ...await act(view.node, call, turn, signal) });
        }
        if (isLast && !signal.aborted) {
            pause(view.node, turn);
            return false;
        }
        return calls.length > 0 && !signal.aborted;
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

    function addQuestion(message, turn) {
        // The images are not part of the conversation with a chat model.
        turn.question = message;
        if (turn.kind === 'chat') messages.push(message);
        for (const again of list.querySelectorAll('.chat-error button, .chat-pause')) again.remove();
        showQuestion(message);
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
        const message = { role: 'user', text: words, images: pictures, sound: file?.url, ...now() };
        const turn = { kind: kind(), model: model.value, text: words, sound: file?.url };
        addQuestion(message, turn);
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
        stopReading();
        messages = [];
        places = new Map();
        gaveUp = false;
        images = [];
        sound = null;
        showImages();
        list.replaceChildren();
        note.textContent = '';
        refresh();
        text.focus();
    });
    globalThis.addEventListener('pagehide', () => {
        stopping?.abort();
        stopReading();
    });

    restoreOptions();
    refresh();
    showSkills();
    text.focus();
})();
