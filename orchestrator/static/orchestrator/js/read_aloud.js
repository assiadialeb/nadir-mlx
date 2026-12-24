// Reads an answer aloud, part by part: the sound starts before the whole text is ready.
(() => {
    const SHORT = 200; // The first part is short, to start soon.
    const LONG = 600;
    const SKIPPED = new Set(['PRE', 'HR']);
    const LINES = { UL: 'LI', OL: 'LI', TABLE: 'TR' };
    // Nothing to hear: it lets the page play the sounds that come later than the click.
    const SILENCE = 'data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==';

    function clean(text) {
        return text
            .replace(/!?\[([^\]\n]*)\]\([^)\n]*\)/g, '$1')
            .replace(/<?https?:\/\/[^\s<>]*[^\s<>.,;:!?)]>?/g, '')
            .replace(/<\/?[a-z][^<>\n]*>/gi, ' ')
            .replace(/[\p{Extended_Pictographic}\u{1F1E6}-\u{1F1FF}\u{FE0F}\u{200D}]/gu, '')
            .replace(/[*_`#~|]+/g, ' ')
            .replace(/\s+/g, ' ')
            .trim();
    }

    /** The lines to read in what renderMarkdown shows. */
    function lines(nodes) {
        return [...nodes].flatMap((node) => {
            const kept = [...(node.childNodes ?? [])];
            if (SKIPPED.has(node.nodeName)) return [];
            if (LINES[node.nodeName]) return kept.flatMap((line) => lines([line]));
            if (node.nodeName === 'TR') return [kept.map((cell) => clean(cell.textContent)).filter(Boolean).join(', ')];
            if (node.nodeName !== 'LI') return [clean(node.textContent)];
            // A list can hold another one.
            const inside = kept.filter((child) => LINES[child.nodeName]);
            const own = kept.filter((child) => !LINES[child.nodeName]).map((child) => child.textContent).join('');
            return [clean(own), ...lines(inside)];
        }).filter((line) => /[\p{L}\p{N}]/u.test(line));
    }

    // A line without a mark at its end still needs a pause.
    const ended = (line) => (/[.!?…:;。！？]$/u.test(line) ? line : `${line}.`);

    /** A sentence can be too long for the model: cut between two words, or anywhere. */
    function pieces(sentence) {
        const found = [];
        let rest = sentence;
        while (rest.length > LONG) {
            const space = rest.lastIndexOf(' ', LONG);
            const end = space > 0 ? space : LONG;
            found.push(rest.slice(0, end));
            rest = rest.slice(end).trim();
        }
        return [...found, rest];
    }

    function speechParts(nodes) {
        const splitter = new Intl.Segmenter(undefined, { granularity: 'sentence' });
        const sentences = lines(nodes).flatMap((line) => [...splitter.segment(ended(line))].flatMap(({ segment }) => pieces(segment.trim())));
        const parts = [];
        for (const sentence of sentences) {
            const last = parts.at(-1);
            const most = parts.length > 1 ? LONG : SHORT;
            if (last && last.length + sentence.length < most) parts[parts.length - 1] = `${last} ${sentence}`;
            else parts.push(sentence);
        }
        return parts;
    }

    function play(audio, url, signal) {
        return new Promise((resolve, reject) => {
            const end = (finish) => (value) => {
                audio.onended = null;
                audio.onerror = null;
                signal.removeEventListener('abort', stop);
                finish(value);
            };
            const stop = () => {
                audio.pause();
                end(resolve)();
            };
            audio.onended = end(resolve);
            audio.onerror = end(() => reject(new Error('This sound cannot be played.')));
            signal.addEventListener('abort', stop, { once: true });
            audio.src = url;
            audio.play().catch(end((error) => (signal.aborted ? resolve() : reject(error))));
        });
    }

    /** Play each part in turn. Call it from the click itself. `makeSound` gives the address of a sound. */
    async function readAloud(parts, makeSound, signal, onStart) {
        const audio = new Audio(SILENCE);
        audio.play().catch(() => {}); // The first real sound tells if it is refused.
        // The next part is made while this one plays. Its error waits for its turn.
        const prepare = (part) => {
            const sound = part && makeSound(part);
            sound?.catch(() => {});
            return sound;
        };
        let next = prepare(parts[0]);
        for (let index = 0; index < parts.length; index += 1) {
            const url = await next;
            if (signal.aborted) return;
            next = prepare(parts[index + 1]);
            if (index === 0) onStart();
            await play(audio, url, signal);
            if (signal.aborted) return;
        }
    }

    Object.assign(globalThis, { readAloud, speechParts });
})();
