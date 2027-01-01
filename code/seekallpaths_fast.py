# -*- coding: utf-8 -*-
"""
seekallpaths_fast.py - ΓΡΗΓΟΡΗ εκδοση του seekpathfr, με ΤΑΥΤΟΣΗΜΑ αποτελεσματα.

Η λογικη, η σειρα των βροχων, οι ποινες (+5/+10/+15) και ακομη και οι
«παραξενιες» του αρχικου κωδικα (μεταβλητες που κρατουν τιμη απο προηγουμενη
επαναληψη, .remove() πανω σε λιστες που ξαναχρησιμοποιουνται) μενουν ΙΔΙΕΣ.
Αλλαζει μονο το ΠΩΣ γινονται πραξεις που δινουν το ιδιο αποτελεσμα:

  1. route.index(x)          -> λεξικο θεσεων (πρωτη εμφανιση, οπως το .index)
  2. if sc not in paths      -> συνολο κλειδιων (ιδια ισοτητα, O(1) αντι O(n))
  3. TT[a][b] σε numpy       -> ιδιοι αριθμοι σε λιστα Python (ιδια αριθμητικη double)
  4. set(l11) σε καθε p2     -> υπολογιζεται μια φορα και ξαναυπολογιζεται μονο
                                οταν αλλαζει η l11
  5. dinroutes               -> ιδια λιστα, χωρις τον διπλο βροχο

Ελεγχος ισοδυναμιας: check_fast_equivalence.py (συγκρινει ΚΑΘΕ ζευγος OD σε
εκατονταδες δικτυα με το αρχικο seekallpaths.py).
"""
import heapq

from seekallpaths import contains


def _key4(sc):
    return (sc[0], tuple(sc[1]), sc[2], tuple(sc[3]))


def seekpathfr_fast(itest, ori, d, routeset, TT, trstops, sp, doit, posmap=None):
    """TT: λιστα λιστων (tt.tolist()). posmap[r][node] = routeset[r].index(node)."""
    if posmap is None:
        posmap = []
        for r in routeset:
            pm = {}
            for q, node in enumerate(r):
                if node not in pm:
                    pm[node] = q
            posmap.append(pm)

    paths = []
    seen4 = set()      # κλειδια των 4-αδων που μπηκαν με ελεγχο "not in paths"
    seen3 = set()      # κλειδια των 3-αδων (3 μετεπιβιβασεις)
    oinroutes = []
    dinroutes = []

    # ---------------- 0 μετεπιβιβασεις ----------------
    sp1 = sp[1]
    for idx, route in enumerate(routeset):
        pm = posmap[idx]
        if ori in pm:
            oinroutes.append(idx)
            if d in pm:
                revr = route[::-1]
                if (contains(sp1, revr) != False) or (contains(sp1, route) != False):
                    s = (sp[0], sp1, 0, [idx, pm[ori], pm[d]])
                    heapq.heappush(paths, s)
                else:
                    start = pm[ori]
                    end = pm[d]
                    if start < end:
                        l = route[start:end + 1]
                    else:
                        l = route[end:start + 1]
                        l.reverse()
                    if len(l) >= 2:
                        path2 = list(l)
                        time = sum(TT[l[k]][l[k + 1]] for k in range(len(l) - 1))
                        score1 = (time, path2, 0, [idx, start, end])
                        heapq.heappush(paths, score1)
    # Στο αρχικο, το dinroutes γεμιζει (με σειρα δεικτη) μολις βρεθει η πρωτη
    # διαδρομη που περιεχει το ori, αλλιως μενει κενο.
    if oinroutes:
        dinroutes = [idx2 for idx2 in range(len(routeset)) if d in posmap[idx2]]

    l1 = []
    l2 = []
    l = []
    nR = len(routeset)
    e_all = [u for u in range(nR)]
    # ln: στο αρχικο ειναι μεταβλητη της συναρτησης και κραταει τιμη αναμεσα
    # στις επαναληψεις. Το ιδιο εδω.
    ln = None

    # ---------------- 1 και 2 μετεπιβιβασεις ----------------
    for i in oinroutes:
        cur = routeset[i]
        pmi = posmap[i]
        start = pmi[ori]
        for j in dinroutes:
            if i != j and cur != routeset[j]:
                cur2 = routeset[j]
                pmj = posmap[j]
                end2 = pmj[d]
                points = trstops[i][j]
                for point in points:
                    if point == ori or point == d:
                        continue
                    end = pmi[point]
                    if start < end:
                        l1 = cur[start:end + 1]
                    else:
                        l1 = cur[end:start + 1]
                        l1 = l1[::-1]
                    start2 = pmj[point]
                    if start2 < end2:
                        l2 = cur2[start2:end2 + 1]
                    else:
                        l2 = cur2[end2:start2 + 1]
                        l2 = l2[::-1]
                    if len(set(l2).intersection(l1)) == 1:
                        if l1[-1] == l2[0]:
                            l1.remove(l1[-1])
                            l = l1 + l2
                        elif l1[0] == l2[-1]:
                            l2.remove(l2[-1])
                            l = l2 + l1
                        path3 = list(l)
                        time = sum(TT[l[k]][l[k + 1]] for k in range(len(l) - 1)) if len(l) >= 2 else 0
                        sc = (time + 5, path3, 1, [i, start, end, j, start2, end2])
                        key = _key4(sc)
                        if key not in seen4:
                            seen4.add(key)
                            heapq.heappush(paths, sc)

                seen = set([i, j])
                posroutes = list(set(e_all).difference(seen))
                ri = routeset[i]
                rj = routeset[j]
                for k in posroutes:
                    rk = routeset[k]
                    if (rk != rj) and (rk != ri) and (ri != rj):
                        group1 = trstops[i][k]
                        group2 = trstops[k][j]
                        interm = rk
                        pmk = posmap[k]
                        g1set = set(group1)
                        if not g1set.isdisjoint(group2):
                            # p2 που δεν ειναι στο group1 (ιδια σειρα με το αρχικο)
                            g2only = [p2 for p2 in group2 if p2 not in g1set]
                            for p1 in group1:
                                endinor = pmi[p1]
                                if start < endinor:
                                    l11 = cur[start:endinor + 1]
                                else:
                                    l11 = cur[endinor:start + 1]
                                    l11 = l11[::-1]
                                s11 = set(l11)
                                startint = pmk[p1]
                                for p2 in g2only:
                                    endint = pmk[p2]
                                    if startint < endint:
                                        l21 = interm[startint:endint + 1]
                                    else:
                                        l21 = interm[endint:startint + 1]
                                        l21 = l21[::-1]
                                    # ιδια σειρα και ιδιο short-circuit με το αρχικο. Το l31
                                    # (καθαρη πραξη χωρις παρενεργειες) φτιαχνεται μονο αν
                                    # περασει ο πρωτος ελεγχος.
                                    if len(s11.intersection(l21)) == 1:
                                        startindr = pmj[p2]
                                        if startindr < end2:
                                            l31 = cur2[startindr:end2 + 1]
                                        else:
                                            l31 = cur2[end2:startindr + 1]
                                            l31 = l31[::-1]
                                        s21 = set(l21)
                                        if len(s21.intersection(l31)) == 1 and len(s11.intersection(l31)) == 0:
                                            if l11[-1] == l21[0]:
                                                l11.remove(l11[-1])
                                                s11 = set(l11)          # η l11 αλλαξε
                                                ln = l11 + l21
                                            elif l11[0] == l21[-1]:
                                                l21.remove(l11[-1])
                                                ln = l21 + l11
                                            if ln[-1] == l31[0]:
                                                l31.remove(l31[0])
                                                ln = ln + l31
                                            elif ln[0] == l31[-1]:
                                                l31.remove(l31[-1])
                                                ln = l31 + ln
                                            path4 = list(ln)
                                            time = sum(TT[ln[k2]][ln[k2 + 1]] for k2 in range(len(ln) - 1)) if len(ln) >= 2 else 0
                                            sc1 = (time + 10, path4, 2, [i, start, endinor, k, startint, endint, j, startindr, end2])
                                            key = _key4(sc1)
                                            if key not in seen4:
                                                seen4.add(key)
                                                heapq.heappush(paths, sc1)

    # ---------------- 3 μετεπιβιβασεις (μονο αν δεν βρεθηκε τιποτα) ----------------
    # Αυτουσιο απο το αρχικο (τρεχει σπανια). Αλλαγη μονο στον ελεγχο "not in".
    if len(paths) == 0 or doit == 1:
        for i in oinroutes:
            for j in dinroutes:
                if i != j:
                    seen = (i, j)
                    e = [u for u in range(len(routeset))]
                    posroutes = list(set(e).difference(seen))
                    comb = []
                    if not posroutes:
                        continue
                    for h in range(len(posroutes)):
                        comb.append(posroutes[h])
                        c1 = []
                        if posroutes[h] != posroutes[-1]:
                            for t in range(h, len(posroutes)):
                                c1.append(posroutes[t])
                            comb.append(c1)
                            comb.append(c1[::-1])
                        combod = []
                    for k in range(len(comb)):
                        if isinstance(comb[k], list):
                            c = comb[k]
                            c.insert(0, i)
                            c.append(j)
                        else:
                            c = [comb[k], ]
                            c.insert(0, i)
                            c.append(j)
                        combod.append(c)
                    for candidset in range(len(combod)):
                        smlists = {}
                        path6 = []
                        nextpoints = []
                        if len(combod[candidset]) == 4:
                            for routeindex in range(len(combod[candidset]) - 2):
                                cur3 = routeset[combod[candidset][routeindex]]
                                cur4 = routeset[combod[candidset][routeindex + 1]]
                                if cur3 == cur4:
                                    continue
                                points = trstops[combod[candidset][routeindex]][combod[candidset][routeindex + 1]]
                                l = []
                                l1 = []
                                for point in points:
                                    if point != ori and point != d:
                                        if routeindex == 0:
                                            start1 = cur3.index(ori)
                                            end1 = cur3.index(point)
                                            if start1 < end1:
                                                l1.append(cur3[start1:end1 + 1])
                                            else:
                                                lhelp1 = cur3[end1:start1 + 1]
                                                lhelp1 = lhelp1[::-1]
                                                l1.append(lhelp1)
                                            smlists[combod[candidset][routeindex]] = l1
                                        start4 = cur4.index(point)
                                        if routeset[combod[candidset][routeindex + 1]] == routeset[combod[candidset][routeindex + 2]]:
                                            continue
                                        nextpoints = trstops[combod[candidset][routeindex + 1]][combod[candidset][routeindex + 2]]
                                        for nextpoint in nextpoints:
                                            if nextpoint != point and nextpoint != ori and nextpoint != d:
                                                end4 = cur4.index(nextpoint)
                                                if start4 < end4:
                                                    candl = (cur4[start4:end4 + 1])
                                                else:
                                                    candl = (cur4[end4:start4 + 1])
                                                    candl = candl[::-1]
                                                if candl not in l:
                                                    l.append(candl)
                                                smlists[combod[candidset][routeindex + 1]] = l
                            l2 = []
                            laststr = routeset[combod[candidset][routeindex + 2]]
                            end23 = laststr.index(d)
                            if routeset[combod[candidset][routeindex + 1]] == routeset[combod[candidset][routeindex + 2]]:
                                continue
                            if nextpoints:
                                for np1 in nextpoints:
                                    if np1 != ori and np1 != d:
                                        start23 = laststr.index(np1)
                                        if start23 < end23:
                                            l2.append(laststr[start23:end23 + 1])
                                        else:
                                            l2help = laststr[end23:start23 + 1]
                                            l2help = l2help[::-1]
                                            l2.append(l2help)
                                        smlists[combod[candidset][routeindex + 2]] = l2
                            flag = 0
                            for r in range(len(routeset)):
                                if r not in smlists:
                                    flag = 1
                            if flag == 1:
                                continue
                            subpaths = []
                            times = 0
                            for candroute in range(0, (len(combod[candidset]) - 1), 2):
                                times += 1
                                rind = combod[candidset][candroute]
                                posib = smlists[rind]
                                r2ind = combod[candidset][candroute + 1]
                                posib2 = smlists[r2ind]
                                for pa1 in posib:
                                    subpath = []
                                    for nextpath in posib2:
                                        if len(set(pa1).intersection(nextpath)) == 1:
                                            if pa1[-1] == nextpath[0]:
                                                pa1.remove(pa1[-1])
                                                subpath = pa1 + nextpath
                                            elif pa1[0] == nextpath[-1]:
                                                nextpath.remove(nextpath[-1])
                                                subpath = nextpath + pa1
                                            if len(subpath) != 0 and subpath not in subpaths:
                                                subpaths.append(subpath)
                            for p in subpaths:
                                for e in subpaths:
                                    if e != p:
                                        if len(set(p).intersection(e)) == 1:
                                            if p[-1] == e[0]:
                                                p.remove(p[-1])
                                                path6 = p + e
                                            elif e[-1] == p[0]:
                                                e.remove(e[-1])
                                                path6 = e + p
                                            sc3 = []
                                            time = 0
                                            if len(path6) != 0:
                                                time = sum(TT[path6[k]][path6[k + 1]] for k in range(len(path6) - 1)) if len(path6) >= 2 else 0
                                                sc3 = (time + 15, list(path6), 3)
                                                key3 = (sc3[0], tuple(sc3[1]))
                                                if key3 not in seen3:
                                                    seen3.add(key3)
                                                    heapq.heappush(paths, sc3)
    return paths


def build_posmap(routeset):
    """posmap[r][node] = routeset[r].index(node): η ΠΡΩΤΗ θεση, οπως το .index()."""
    out = []
    for r in routeset:
        pm = {}
        for q, node in enumerate(r):
            if node not in pm:
                pm[node] = q
        out.append(pm)
    return out
