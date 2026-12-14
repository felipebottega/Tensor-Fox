(() => {
    'use strict';
    // Resolve URLs from this script, independently of the current document depth.
    const script = document.currentScript;
    if (!script || !script.src) return;
    const staticRoot = new URL('./', script.src);
    const docsRoot = new URL('../', staticRoot);

    const normalize = value => value.trim().toLowerCase()
        .replace(/\([^)]*\)\s*$/, '').replace(/^tfx\./, '').replace(/\s+/g, '_');

    function rank(name, query) {
        const full = normalize(name);
        const short = full.split('.').pop();
        if (full === query || short === query) return 0;
        if (full.endsWith('.' + query)) return 1;
        if (short.startsWith(query)) return 2;
        if (full.includes('.' + query)) return 3;
        if (short.includes(query)) return 4;
        if (full.includes(query)) return 5;
        return Infinity;
    }

    function init() {
        const nav = document.querySelector('.wy-side-nav-search');
        if (!nav || document.getElementById('tfx-api-query')) return;
        const box = document.createElement('section');
        box.className = 'tfx-api-search';
        const label = document.createElement('label');
        label.htmlFor = 'tfx-api-query';
        label.textContent = 'Find API functions';
        const input = document.createElement('input');
        input.type = 'text';
        input.id = 'tfx-api-query';
        input.placeholder = 'e.g. cpd_error_lower_bound';
        input.autocomplete = 'off';
        input.spellcheck = false;
        input.setAttribute('aria-controls', 'tfx-api-results');
        const status = document.createElement('div');
        status.className = 'tfx-api-status';
        status.setAttribute('role', 'status');
        const list = document.createElement('ul');
        list.id = 'tfx-api-results';
        list.className = 'tfx-api-results';
        list.hidden = true;
        box.append(label, input, status, list);
        nav.insertAdjacentElement('afterend', box);
        let indexPromise;
        let generation = 0;

        function getIndex() {
            if (!indexPromise) {
                indexPromise = fetch(new URL('api-symbols.json', staticRoot), {credentials: 'same-origin'})
                    .then(response => {
                        if (!response.ok) throw new Error('API index unavailable');
                        return response.json();
                    })
                    .then(data => {
                        if (!Array.isArray(data)) throw new Error('Invalid API index');
                        return data.filter(obj => typeof obj.name === 'string' && typeof obj.url === 'string');
                    })
                    .catch(error => { indexPromise = undefined; throw error; });
            }
            return indexPromise;
        }

        function close() {
            generation++;
            list.hidden = true;
            list.replaceChildren();
            status.textContent = '';
        }

        async function update() {
            const ticket = ++generation;
            const query = normalize(input.value);
            list.replaceChildren();
            list.hidden = true;
            if (!query) { status.textContent = ''; return; }
            status.textContent = 'Searching API...';
            try {
                const objects = await getIndex();
                if (ticket !== generation) return;
                const matches = objects.map(obj => ({obj, score: rank(obj.name, query)}))
                    .filter(match => Number.isFinite(match.score))
                    .sort((a, b) => a.score - b.score || a.obj.name.localeCompare(b.obj.name));
                const seen = new Set();
                const unique = matches.filter(({obj}) => {
                    if (seen.has(obj.url)) return false;
                    seen.add(obj.url); return true;
                });
                for (const {obj} of unique.slice(0, 12)) {
                    const li = document.createElement('li');
                    const a = document.createElement('a');
                    a.href = new URL(obj.url, docsRoot).href;
                    const name = document.createElement('strong');
                    name.textContent = obj.name.split('.').pop();
                    const context = document.createElement('small');
                    context.textContent = `${obj.kind} · ${obj.name}`;
                    a.append(name, context);
                    li.append(a);
                    list.append(li);
                }
                list.hidden = !unique.length;
                status.textContent = unique.length === 0 ? 'No API symbols found.' :
                    unique.length > 12 ? `Showing 12 of ${unique.length} matches. Refine your search.` :
                    `${unique.length} API ${unique.length === 1 ? 'match' : 'matches'}.`;
            } catch (_) {
                if (ticket === generation) status.textContent = 'API search unavailable. Use Search docs above.';
            }
        }

        input.addEventListener('input', update);
        input.addEventListener('focus', () => { if (input.value.trim() && list.hidden) update(); });
        box.addEventListener('keydown', event => {
            const links = Array.from(list.querySelectorAll('a'));
            if (event.key === 'Escape') { close(); input.focus(); close(); return; }
            if (list.hidden || !links.length) return;
            const current = links.indexOf(document.activeElement);
            if (event.key === 'ArrowDown') {
                event.preventDefault(); links[Math.min(current + 1, links.length - 1)].focus();
            } else if (event.key === 'ArrowUp') {
                event.preventDefault(); (current <= 0 ? input : links[current - 1]).focus();
            } else if (event.key === 'Enter' && event.target === input) {
                event.preventDefault();
                if (links.length === 1) links[0].click();
                else links[0].focus();
            }
        });
        document.addEventListener('click', event => { if (!box.contains(event.target)) close(); });
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
