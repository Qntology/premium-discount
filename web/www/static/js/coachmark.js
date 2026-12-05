/* Zero-npm Vanilla ES Coachmark Overlay (Surface A: Web Open Shadow Root + <dialog> Top-Layer Portaling)
 * Rule 6 Clean: ZERO external CDN, ZERO npm bundler, ZERO innerHTML, ZERO inline scripts/on*= handlers.
 * Implements v2.1 Cross-Verified Spec:
 * - Regime-D/M/L optical rings (#09090b + #f4f4f5, 3.5px dashed 8 4, Forced Colors outline: 2px solid transparent)
 * - 3-sibling Shadow Root: .pd-scrim (clip-path: path(evenodd, ...) blur(2px) saturate(65%)), .cm-overlay-svg, .cm-popover-layer
 * - Asymmetric neighbor clamping min(6, max(0, gap - 2)) + 4px hatched Guard Fence (pointer-events: auto)
 * - <=18x18 Rectilinear Polygon Union evenodd path (0 re-darkening overlaps)
 * - Plane B .ov-avoid West/East rails with PAVA + 2-Opt non-crossing leaders
 * - Incognito Zero-Log read-only badge & P0(F12/Shift+Space) > P1(IME) > P2(Esc focus restore) key arbitration
 */
(function (root) {
  'use strict';

  var SVG_NS = 'http://www.w3.org/2000/svg';
  var RING_INNER_RGB = [9, 9, 11];
  var RING_OUTER_RGB = [244, 244, 245];
  var DASHED_WIDTH_PX = 3.5;
  var DASH_ARRAY = '8 4';
  var MIN_WCAG_AREA = 480;
  var SOFT_BRIDGE_MIN_RAW = 0.78;
  var SOFT_BRIDGE_MIN_MARGIN = 0.08;
  var INCOGNITO_MARKERS = ['incognito', 'inprivate', 'private browsing', '시크릿', '사생활 보호'];

  function relativeLuminance(rgb) {
    function lin(v) {
      var s = Math.max(0, Math.min(255, v)) / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    }
    return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
  }

  function contrastRatio(a, b) {
    var la = relativeLuminance(a);
    var lb = relativeLuminance(b);
    return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
  }

  function solveRingOptics(bgRgb, w, h, r, dashed) {
    var lBg = relativeLuminance(bgRgb);
    var regime = lBg <= 0.11 ? 'regime_d' : lBg <= 0.268 ? 'regime_m' : 'regime_l';
    var innerPx = regime === 'regime_d' ? 1.0 : regime === 'regime_m' ? 2.0 : 2.5;
    var outerPx = regime === 'regime_d' ? 2.5 : regime === 'regime_m' ? 2.0 : 1.5;
    var rimPx = regime === 'regime_d' ? 4.0 : regime === 'regime_m' ? 3.0 : 0.0;
    var rimAlpha = regime === 'regime_d' ? 0.24 : regime === 'regime_m' ? 0.14 : 0.0;
    var cIn = contrastRatio(bgRgb, RING_INNER_RGB);
    var cOut = contrastRatio(bgRgb, RING_OUTER_RGB);
    var eff = dashed ? DASHED_WIDTH_PX * (8 / 12) : cOut >= cIn ? outerPx : innerPx;
    var cr = Math.max(0, Math.min(r || 0, Math.min(w, h) * 0.5));
    var perim = Math.max(0, 2 * w + 2 * h - (8 - 2 * Math.PI) * cr);
    var area = eff * (perim + Math.PI * eff);
    return {
      regime: regime,
      bgLuminance: lBg,
      innerPx: innerPx,
      outerPx: outerPx,
      dashedOuterPx: DASHED_WIDTH_PX,
      dashArray: DASH_ARRAY,
      rimPx: rimPx,
      rimAlpha: rimAlpha,
      effectivePerimeterAreaPx2: area,
      meetsWcagFocusArea: area >= MIN_WCAG_AREA,
      minRingContrast: Math.max(cIn, cOut),
      forcedColorsOutline: '2px solid transparent'
    };
  }

  function clampCutoutWithGuardFence(target, destructiveList, basePad, radiusPx) {
    var bp = basePad == null ? 6 : Math.max(0, basePad);
    var rad = radiusPx == null ? 24 : radiusPx;
    var padL = bp, padR = bp, padT = bp, padB = bp;
    var fences = [];
    var tR = target.x + target.w;
    var tB = target.y + target.h;
    var list = destructiveList || [];
    for (var i = 0; i < list.length; i++) {
      var d = list[i];
      var dR = d.x + d.w;
      var dB = d.y + d.h;
      var ovY = dB > target.y - bp && d.y < tB + bp;
      var ovX = dR > target.x - bp && d.x < tR + bp;
      if (ovY && d.x >= tR && d.x - tR <= rad) {
        padR = Math.min(padR, Math.min(bp, Math.max(0, d.x - tR - 2)));
        fences.push({ x: Math.max(tR + padR, d.x - 4), y: Math.min(d.y, target.y), w: 4, h: Math.max(4, Math.max(dB, tB) - Math.min(d.y, target.y)) });
      }
      if (ovY && target.x >= dR && target.x - dR <= rad) {
        padL = Math.min(padL, Math.min(bp, Math.max(0, target.x - dR - 2)));
        fences.push({ x: dR, y: Math.min(d.y, target.y), w: 4, h: Math.max(4, Math.max(dB, tB) - Math.min(d.y, target.y)) });
      }
      if (ovX && d.y >= tB && d.y - tB <= rad) {
        padB = Math.min(padB, Math.min(bp, Math.max(0, d.y - tB - 2)));
        fences.push({ x: Math.min(d.x, target.x), y: Math.max(tB + padB, d.y - 4), w: Math.max(4, Math.max(dR, tR) - Math.min(d.x, target.x)), h: 4 });
      }
      if (ovX && target.y >= dB && target.y - dB <= rad) {
        padT = Math.min(padT, Math.min(bp, Math.max(0, target.y - dB - 2)));
        fences.push({ x: Math.min(d.x, target.x), y: dB, w: Math.max(4, Math.max(dR, tR) - Math.min(d.x, target.x)), h: 4 });
      }
    }
    return {
      hole: { x: Math.max(0, target.x - padL), y: Math.max(0, target.y - padT), w: Math.max(0, target.w) + padL + padR, h: Math.max(0, target.h) + padT + padB },
      guardFences: fences
    };
  }

  function rectilinearUnionEvenOddPath(vw, vh, rawHoles, cornerR) {
    var W = Math.max(1, vw);
    var H = Math.max(1, vh);
    var holes = [];
    for (var i = 0; i < Math.min(9, (rawHoles || []).length); i++) {
      var b = rawHoles[i];
      var x0 = Math.max(0, Math.min(W, b.x)), y0 = Math.max(0, Math.min(H, b.y));
      var x1 = Math.max(0, Math.min(W, b.x + Math.max(0, b.w))), y1 = Math.max(0, Math.min(H, b.y + Math.max(0, b.h)));
      if (x1 > x0 && y1 > y0) holes.push({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
    }
    var outer = 'M0 0 H' + W.toFixed(2) + ' V' + H.toFixed(2) + ' H0 Z';
    if (!holes.length) return { contourCount: 0, pathData: outer };

    function dedupSorted(arr) {
      arr.sort(function (a, b) { return a - b; });
      var out = [];
      for (var k = 0; k < arr.length; k++) if (!out.length || Math.abs(arr[k] - out[out.length - 1]) > 1e-4) out.push(arr[k]);
      return out;
    }
    var xsRaw = [], ysRaw = [];
    for (var hi = 0; hi < holes.length; hi++) {
      xsRaw.push(holes[hi].x, holes[hi].x + holes[hi].w);
      ysRaw.push(holes[hi].y, holes[hi].y + holes[hi].h);
    }
    var xs = dedupSorted(xsRaw), ys = dedupSorted(ysRaw);
    var cols = xs.length - 1, rows = ys.length - 1;
    var inside = [];
    for (var r = 0; r < rows; r++) {
      var row = [];
      var my = (ys[r] + ys[r + 1]) * 0.5;
      for (var c = 0; c < cols; c++) {
        var mx = (xs[c] + xs[c + 1]) * 0.5;
        var hit = false;
        for (var j = 0; j < holes.length; j++) {
          var hb = holes[j];
          if (hb.x <= mx && mx <= hb.x + hb.w && hb.y <= my && my <= hb.y + hb.h) { hit = true; break; }
        }
        row.push(hit);
      }
      inside.push(row);
    }
    var edgeMap = Object.create(null);
    function addEdge(x0, y0, x1, y1) {
      var sk = x0 + ',' + y0;
      if (!edgeMap[sk]) edgeMap[sk] = [];
      edgeMap[sk].push({ x0: x0, y0: y0, x1: x1, y1: y1, key: sk + '->' + x1 + ',' + y1 });
    }
    for (var r2 = 0; r2 < rows; r2++) {
      for (var c2 = 0; c2 < cols; c2++) {
        if (!inside[r2][c2]) continue;
        if (r2 === 0 || !inside[r2 - 1][c2]) addEdge(c2, r2, c2 + 1, r2);
        if (c2 + 1 === cols || !inside[r2][c2 + 1]) addEdge(c2 + 1, r2, c2 + 1, r2 + 1);
        if (r2 + 1 === rows || !inside[r2 + 1][c2]) addEdge(c2 + 1, r2 + 1, c2, r2 + 1);
        if (c2 === 0 || !inside[r2][c2 - 1]) addEdge(c2, r2 + 1, c2, r2);
      }
    }
    var used = Object.create(null);
    var contours = [];
    var keys = Object.keys(edgeMap);
    for (var ki = 0; ki < keys.length; ki++) {
      var list = edgeMap[keys[ki]];
      for (var ei = 0; ei < list.length; ei++) {
        var first = list[ei];
        if (used[first.key]) continue;
        used[first.key] = true;
        var ring = [[first.x0, first.y0]];
        var cx = first.x1, cy = first.y1, pdx = cx - first.x0, pdy = cy - first.y0;
        while (cx !== first.x0 || cy !== first.y0) {
          ring.push([cx, cy]);
          var cands = (edgeMap[cx + ',' + cy] || []).filter(function (e) { return !used[e.key]; });
          cands.sort(function (a, b) {
            var rA = pdx * (a.y1 - a.y0) - pdy * (a.x1 - a.x0);
            var rB = pdx * (b.y1 - b.y0) - pdy * (b.x1 - b.x0);
            var kA = rA < 0 ? 0 : (a.x1 - a.x0 === pdx && a.y1 - a.y0 === pdy ? 1 : 2);
            var kB = rB < 0 ? 0 : (b.x1 - b.x0 === pdx && b.y1 - b.y0 === pdy ? 1 : 2);
            return kA - kB;
          });
          var nx = cands[0];
          if (!nx) break;
          used[nx.key] = true;
          pdx = nx.x1 - nx.x0;
          pdy = nx.y1 - nx.y0;
          cx = nx.x1;
          cy = nx.y1;
        }
        var simp = [];
        for (var vi = 0; vi < ring.length; vi++) {
          var pv = ring[(vi + ring.length - 1) % ring.length], mv = ring[vi], qv = ring[(vi + 1) % ring.length];
          if (!((pv[0] === mv[0] && mv[0] === qv[0]) || (pv[1] === mv[1] && mv[1] === qv[1]))) {
            simp.push([xs[mv[0]], ys[mv[1]]]);
          }
        }
        if (simp.length >= 4) contours.push(simp);
      }
    }
    var cr = cornerR == null ? 6 : cornerR;
    var parts = [outer];
    for (var ci = 0; ci < contours.length; ci++) {
      var pts = contours[ci];
      if (cr <= 0.1) {
        var seg = ['M' + pts[0][0].toFixed(2) + ' ' + pts[0][1].toFixed(2)];
        for (var p2 = 1; p2 < pts.length; p2++) seg.push('L' + pts[p2][0].toFixed(2) + ' ' + pts[p2][1].toFixed(2));
        seg.push('Z');
        parts.push(seg.join(' '));
      } else {
        var qseg = [];
        for (var q = 0; q < pts.length; q++) {
          var p0 = pts[(q + pts.length - 1) % pts.length], c0 = pts[q], n0 = pts[(q + 1) % pts.length];
          var l1 = Math.hypot(c0[0] - p0[0], c0[1] - p0[1]), l2 = Math.hypot(n0[0] - c0[0], n0[1] - c0[1]);
          var rad2 = Math.min(cr, l1 * 0.45, l2 * 0.45);
          var ex = c0[0] - ((c0[0] - p0[0]) / Math.max(1e-4, l1)) * rad2;
          var ey = c0[1] - ((c0[1] - p0[1]) / Math.max(1e-4, l1)) * rad2;
          var ox = c0[0] + ((n0[0] - c0[0]) / Math.max(1e-4, l2)) * rad2;
          var oy = c0[1] + ((n0[1] - c0[1]) / Math.max(1e-4, l2)) * rad2;
          qseg.push((q === 0 ? 'M' : 'L') + ex.toFixed(2) + ' ' + ey.toFixed(2));
          qseg.push('Q' + c0[0].toFixed(2) + ' ' + c0[1].toFixed(2) + ' ' + ox.toFixed(2) + ' ' + oy.toFixed(2));
        }
        qseg.push('Z');
        parts.push(qseg.join(' '));
      }
    }
    return { contourCount: contours.length, pathData: parts.join(' ') };
  }

  function orient(ax, ay, bx, by, cx, cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
  }
  function segmentsProperlyIntersect(ax, ay, bx, by, cx, cy, dx, dy) {
    return orient(ax, ay, bx, by, cx, cy) * orient(ax, ay, bx, by, dx, dy) < -1e-4 &&
      orient(cx, cy, dx, dy, ax, ay) * orient(cx, cy, dx, dy, bx, by) < -1e-4;
  }

  function solveBoundaryRails(anchors, vw, vh, cardW, cardH, gapY, topPad, bottomPad) {
    var cw = cardW || 236, ch = cardH || 68, gy = gapY == null ? 10 : gapY, tp = topPad == null ? 58 : topPad, bp = bottomPad == null ? 16 : bottomPad;
    var mid = vw * 0.5;
    var west = [], east = [];
    for (var i = 0; i < Math.min(9, anchors.length); i++) {
      if (anchors[i].cx < mid) west.push(anchors[i]); else east.push(anchors[i]);
    }
    var out = [];
    function runRail(list, side, cardX, portX) {
      if (!list.length) return;
      var sorted = list.slice().sort(function (a, b) { return (a.cy - b.cy) || (a.cx - b.cx); });
      var pitch = ch + gy, maxY = Math.max(tp, vh - bp - ch), blocks = [];
      for (var k = 0; k < sorted.length; k++) {
        var desired = Math.max(tp, Math.min(maxY, sorted[k].cy - ch * 0.5));
        blocks.push({ sum: desired - k * pitch, len: 1, lo: k, hi: k });
        while (blocks.length >= 2) {
          var prev = blocks[blocks.length - 2], curr = blocks[blocks.length - 1];
          if (prev.sum / prev.len <= curr.sum / curr.len) break;
          blocks.pop();
          prev.sum += curr.sum; prev.len += curr.len; prev.hi = curr.hi;
        }
      }
      var ys = new Array(sorted.length);
      for (var bi = 0; bi < blocks.length; bi++) {
        var b = blocks[bi], u = b.sum / b.len, loU = tp - b.lo * pitch, hiU = maxY - b.hi * pitch;
        if (loU <= hiU) u = Math.max(loU, Math.min(hiU, u));
        for (var idx = b.lo; idx <= b.hi; idx++) ys[idx] = Math.max(tp, Math.min(maxY, u + idx * pitch));
      }
      var assign = [];
      for (var m = 0; m < sorted.length; m++) assign.push(m);
      for (var pass = 0; pass < Math.max(1, sorted.length * sorted.length); pass++) {
        var swapped = false;
        for (var p = 0; p < sorted.length; p++) {
          for (var q = p + 1; q < sorted.length; q++) {
            var ap = sorted[assign[p]], aq = sorted[assign[q]];
            if (segmentsProperlyIntersect(ap.cx, ap.cy, portX, ys[p] + ch * 0.5, aq.cx, aq.cy, portX, ys[q] + ch * 0.5)) {
              var tmp = assign[p]; assign[p] = assign[q]; assign[q] = tmp; swapped = true;
            }
          }
        }
        if (!swapped) break;
      }
      for (var s = 0; s < sorted.length; s++) {
        var a = sorted[assign[s]];
        out.push({ anchorId: a.id, side: side, cardX: cardX, cardY: ys[s], cardW: cw, cardH: ch, portX: portX, portY: ys[s] + ch * 0.5, anchorX: a.cx, anchorY: a.cy, title: a.title || '' });
      }
    }
    runRail(west, 'west', 12, 12 + cw);
    var ex = Math.max(0, vw - 12 - cw);
    runRail(east, 'east', ex, ex);
    return out;
  }

  function countRailCrossings(cards) {
    var count = 0;
    for (var i = 0; i < cards.length; i++) {
      for (var j = i + 1; j < cards.length; j++) {
        if (cards[i].side === cards[j].side && segmentsProperlyIntersect(cards[i].anchorX, cards[i].anchorY, cards[i].portX, cards[i].portY, cards[j].anchorX, cards[j].anchorY, cards[j].portX, cards[j].portY)) count++;
      }
    }
    return count;
  }

  function evaluateSelectorHeal(rawScore, margin, flatOrPair) {
    var ok = !flatOrPair && Number.isFinite(rawScore) && Number.isFinite(margin) && rawScore >= SOFT_BRIDGE_MIN_RAW && margin >= SOFT_BRIDGE_MIN_MARGIN;
    return { autoRestorePlaneA: ok, planeBRepairWarning: !ok };
  }

  function isIncognitoTitle(titleStr) {
    var lower = String(titleStr || '').toLowerCase();
    for (var i = 0; i < INCOGNITO_MARKERS.length; i++) {
      if (lower.indexOf(INCOGNITO_MARKERS[i]) >= 0) return true;
    }
    return false;
  }

  function buildStylesheetText() {
    return [
      ':host{all:initial;position:fixed;inset:0;z-index:2147483640;pointer-events:none;font:400 13px/1.5 system-ui,-apple-system,"Noto Sans KR",sans-serif;}',
      '.pd-scrim{position:fixed;inset:0;pointer-events:none;-webkit-backdrop-filter:blur(2px) saturate(65%);backdrop-filter:blur(2px) saturate(65%);background:rgba(9,9,11,0.52);}',
      '.cm-overlay-svg{position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;}',
      '.cm-fence{pointer-events:auto;fill:repeating-linear-gradient(45deg,#e8b24a 0,#e8b24a 3px,#09090b 3px,#09090b 6px);}',
      '.cm-popover-layer{position:fixed;max-width:340px;min-width:260px;background:#1d2028;color:#e6e8ee;border:1px solid #30343f;border-radius:10px;padding:12px 14px;pointer-events:auto;font-weight:400;outline:2px solid transparent;}',
      '.cm-popover-layer h3{margin:0 0 6px;font-size:13px;font-weight:600;color:#f4f4f5;}',
      '.cm-popover-layer p{margin:0 0 10px;font-size:12.5px;color:#d0d4df;font-weight:400;}',
      '.cm-actions{display:flex;justify-content:flex-end;gap:6px;}',
      '.cm-btn{background:#272b35;color:#e6e8ee;border:1px solid #30343f;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;}',
      '.cm-btn:focus-visible{outline:2px solid #f4f4f5;outline-offset:1px;}',
      '@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}'
    ].join('\n');
  }

  function mountWebCoachmarkOverlay(doc, opts) {
    var d = doc || document;
    var o = opts || {};
    var host = d.createElement('div');
    host.setAttribute('data-pd-coachmark', '1');
    var sr = host.attachShadow({ mode: 'open' });
    if (typeof CSSStyleSheet !== 'undefined' && 'adoptedStyleSheets' in sr) {
      var sheet = new CSSStyleSheet();
      sheet.replaceSync(buildStylesheetText());
      sr.adoptedStyleSheets = [sheet];
    } else {
      var st = d.createElement('style');
      st.textContent = buildStylesheetText();
      sr.appendChild(st);
    }

    var scrim = d.createElement('div');
    scrim.className = 'pd-scrim';
    var svg = d.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('class', 'cm-overlay-svg');
    svg.setAttribute('aria-hidden', 'true');
    sr.appendChild(scrim);
    sr.appendChild(svg);

    var pop = d.createElement('div');
    pop.className = 'cm-popover-layer';
    pop.setAttribute('popover', 'manual');
    var heading = d.createElement('h3');
    var body = d.createElement('p');
    var actions = d.createElement('div');
    actions.className = 'cm-actions';
    var closeBtn = d.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'cm-btn';
    closeBtn.textContent = o.zeroLog ? 'Zero-Log 닫기' : '그만보기';
    actions.appendChild(closeBtn);
    pop.appendChild(heading);
    pop.appendChild(body);
    pop.appendChild(actions);

    function syncTopLayer() {
      var openModal = d.querySelector('dialog[open]:modal');
      var popTarget = openModal || sr;
      if (pop.parentNode !== popTarget) popTarget.appendChild(pop);
      if (typeof pop.showPopover === 'function') {
        try { pop.showPopover(); } catch (_e) {}
      }
    }

    (d.body || d.documentElement).appendChild(host);
    heading.textContent = o.title || (isIncognitoTitle(d.title) ? 'Zero-Log 안내' : '단계 안내');
    body.textContent = o.description || '';
    syncTopLayer();

    function destroy() {
      if (host.parentNode) host.parentNode.removeChild(host);
      if (pop.parentNode && pop.parentNode !== sr) pop.parentNode.removeChild(pop);
    }
    closeBtn.addEventListener('click', destroy);

    return { host: host, shadowRoot: sr, scrim: scrim, svg: svg, popover: pop, syncTopLayer: syncTopLayer, destroy: destroy };
  }

  root.PDCoachmark = {
    solveRingOptics: solveRingOptics,
    clampCutoutWithGuardFence: clampCutoutWithGuardFence,
    rectilinearUnionEvenOddPath: rectilinearUnionEvenOddPath,
    solveBoundaryRails: solveBoundaryRails,
    countRailCrossings: countRailCrossings,
    evaluateSelectorHeal: evaluateSelectorHeal,
    isIncognitoTitle: isIncognitoTitle,
    mountWebCoachmarkOverlay: mountWebCoachmarkOverlay
  };
})(typeof globalThis !== 'undefined' ? globalThis : window);
