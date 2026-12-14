(() => {
    function init() {
        const menu = document.querySelector('.wy-menu-vertical');
        if (!menu || menu.classList.contains('tfx-tree')) return;
        let counter = 0;

        function toggleFor(list, label, group) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = group ? 'tfx-group-toggle' : 'tfx-item-toggle';
            const icon = document.createElement('span');
            icon.className = 'tfx-toggle-icon';
            icon.setAttribute('aria-hidden', 'true');
            button.append(icon);
            if (group) button.append(document.createTextNode(label));
            if (!list.id) list.id = `tfx-nav-${++counter}`;
            button.setAttribute('aria-controls', list.id);
            list.classList.add('tfx-branch');
            function setOpen(open) {
                list.classList.toggle('tfx-open', open);
                button.setAttribute('aria-expanded', String(open));
                button.setAttribute('aria-label', `${open ? 'Collapse' : 'Expand'} ${label}`);
                icon.textContent = open ? '−' : '+';
            }
            setOpen(false);
            button.addEventListener('click', event => {
                event.stopPropagation();
                setOpen(button.getAttribute('aria-expanded') !== 'true');
            });
            return button;
        }

        // Sphinx emits each toctree caption followed by its list.
        for (const caption of menu.querySelectorAll('p.caption')) {
            const list = caption.nextElementSibling;
            if (!list || list.tagName !== 'UL') continue;
            const label = caption.textContent.trim();
            caption.replaceChildren(toggleFor(list, label, true));
        }
        // Keep links navigable, with a separate disclosure button to the left.
        for (const item of menu.querySelectorAll('li')) {
            const list = Array.from(item.children).find(node => node.tagName === 'UL');
            const link = Array.from(item.children).find(node => node.tagName === 'A');
            if (!list || !link || !list.children.length) continue;
            const label = link.textContent.trim();
            item.classList.add('tfx-parent');
            item.insertBefore(toggleFor(list, label, false), link);
        }
        menu.classList.add('tfx-tree');
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
