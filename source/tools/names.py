"""The names of the parts, from the one list all pages share (research/names/names.txt; the rule: research/names/RULE.md)."""
import os, re

LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../research/names/names.txt')


def names(page):
    """{'parts': {key: (name, more)}, 'piece': {id: the part it was cut from}, 'group': {old: (new,)}, 'chip': {old: (new, detail)}} of one page. `more` may hold
    'also' (other names, said on the sheet), 'find' (words only the search knows) and 'short' (the label on the model)."""
    out, here = {'parts': {}, 'piece': {}, 'group': {}, 'chip': {}}, None
    for n, line in enumerate(open(LIST), 1):
        line = line.strip()
        if not line or line[0] == '#':
            continue
        if line[0] == '[':
            here = line[1:-1]
            continue
        if here != page:
            continue
        if ' = ' in line:
            piece, whole = line.split(' = ')
            out['piece'][piece] = whole
            continue
        key, name, *rest = [x.strip() for x in line.split('|')]
        kind, _, old = key.partition(': ')
        table, key = (out[kind], old) if old else (out['parts'], key)
        assert key not in table, f'{LIST}:{n}: {key} is there twice'
        words = [w.strip() for w in (rest or [''])[0].split(';') if w.strip()]
        more = {'also': [w for w in words if w[0] != '?'], 'find': [w[1:] for w in words if w[0] == '?'], 'short': (rest + ['', ''])[1]}
        table[key] = (name, *rest) if old else (name, {k: v for k, v in more.items() if v})
    return out


def sided(name, side):
    """The name with its side: "Femur" becomes "Left femur", "Arteries of the ~ foot" "Arteries of the left foot"."""
    if not side:
        return name.replace('the ~ ', 'the ')
    return name.replace('~', side) if '~' in name else f'{side.capitalize()} {name[0].lower() + name[1:]}'


def called(table, pid):
    """(name, more) of a part by its whole id or by its id without the side; None if the list does not have it."""
    pid = table['piece'].get(pid, pid)
    if pid in table['parts']:
        name, more = table['parts'][pid]
        return sided(name, None), more
    side = re.search(r'(?:^|-of-)(left|right)-', pid)
    key = re.sub(r'-of-(left|right)-', '-of-', re.sub(r'^(left|right)-', '', pid))
    if key not in table['parts']:
        return None
    name, more = table['parts'][key]
    return sided(name, side[1]), {**more, **({'short': sided(more['short'], side[1])} if 'short' in more else {})}
