// Sofascore season collector: runs inside the Sofascore tournament page (Stats > Detailed).
// Reads the detailed player table 6 columns at a time and keeps the top 200 players by
// average rating with 900+ minutes, in the same columns/order as the 2025/26 file.
window.SC = window.SC || {};
SC.sleep = ms => new Promise(r => { const t0 = Date.now(); const tick = () => (Date.now() - t0 >= ms ? r() : setTimeout(tick, Math.min(100, ms))); tick(); });
SC.COLS = [
  ['rating', 'Average Sofascore Rating'], ['goals', 'Goals'], ['expectedGoals', 'Expected goals (xG)'],
  ['bigChancesMissed', 'Big chances missed'], ['successfulDribbles', 'Succ. dribbles'],
  ['successfulDribblesPercentage', 'Successful dribbles %'], ['totalShots', 'Total shots'],
  ['shotsOnTarget', 'Shots on target'], ['shotsOffTarget', 'Shots off target'],
  ['goalConversionPercentage', 'Goal conversion %'], ['penaltiesTaken', 'Penalties taken'],
  ['penaltyGoals', 'Penalty goals'], ['penaltyWon', 'Penalties won'], ['shotFromSetPiece', 'Shots from set piece'],
  ['freeKickGoal', 'Free kick goals'], ['goalsFromInsideTheBox', 'Goals from inside the box'],
  ['goalsFromOutsideTheBox', 'Goals from outside the box'], ['headedGoals', 'Headed goals'],
  ['leftFootGoals', 'Left-footed goals'], ['rightFootGoals', 'Right-footed goals'], ['hitWoodwork', 'Hit woodwork'],
  ['offsides', 'Offsides'], ['penaltyConversion', 'Penalty conversion'], ['setPieceConversion', 'Set piece conversion %'],
  ['tackles', 'Tackles'], ['interceptions', 'Interceptions'], ['penaltyConceded', 'Penalties committed'],
  ['clearances', 'Clearances'], ['errorLeadToGoal', 'Errors leading to goal'], ['errorLeadToShot', 'Errors leading to shot'],
  ['ownGoals', 'Own goals'], ['dribbledPast', 'Dribbled past'], ['cleanSheet', 'Clean sheets'],
  ['bigChancesCreated', 'Big chances created'], ['assists', 'Assists'], ['accuratePasses', 'Accurate passes'],
  ['inaccuratePasses', 'Inaccurate passes'], ['totalPasses', 'Total passes'], ['accuratePassesPercentage', 'Accurate passes %'],
  ['accurateOwnHalfPasses', 'Passes in own half (acc.)'], ['accurateOppositionHalfPasses', 'Passes in opposition half (acc.)'],
  ['accurateFinalThirdPasses', 'Accurate final third passes'], ['keyPasses', 'Key passes'], ['accurateCrosses', 'Accurate crosses'],
  ['accurateCrossesPercentage', 'Accurate crosses %'], ['accurateLongBalls', 'Long balls (accurate)'],
  ['accurateLongBallsPercentage', 'Accurate long balls %'], ['passToAssist', 'Passes to assist'], ['saves', 'Total saves'],
  ['penaltyFaced', 'Penalties faced (saved)'], ['penaltySave', 'Penalties saved'], ['savedShotsFromInsideTheBox', 'Saves from inside box'],
  ['savedShotsFromOutsideTheBox', 'Saved shots from outside the box'], ['goalsConcededInsideTheBox', 'Goals conceded inside the box'],
  ['goalsConcededOutsideTheBox', 'Goals conceded outside the box'], ['punches', 'Punches'], ['runsOut', 'Runs out'],
  ['successfulRunsOut', 'Successful runs out'], ['highClaims', 'High claims'], ['crossesNotClaimed', 'Crosses not claimed'],
  ['yellowCards', 'Yellow cards'], ['redCards', 'Red cards'], ['groundDuelsWon', 'Ground duels (won)'],
  ['groundDuelsWonPercentage', 'Ground duels won %'], ['aerialDuelsWon', 'Aerial duels won'],
  ['aerialDuelsWonPercentage', 'Aerial duels won %'], ['totalDuelsWon', 'Total duels won'], ['totalDuelsWonPercentage', 'Total duels won %'],
  ['minutesPlayed', 'Minutes played'], ['wasFouled', 'Was fouled'], ['fouls', 'Fouls'], ['dispossessed', 'Dispossessed'],
  ['possessionLost', 'Possession lost'], ['appearances', 'Appearances'], ['matchesStarted', 'Started'],
  ['blockedShots', 'Shots blocked (by opponents)'], ['outfielderBlocks', 'Blocks made (defensive)'],
];
// 6 columns per pass; the first pass has what the selection needs. The two "Blocked shots"
// columns share a header text, so they sit in different passes.
SC.CHUNKS = (() => {
  const first = ['rating', 'minutesPlayed', 'appearances', 'matchesStarted', 'goals', 'expectedGoals'];
  const rest = SC.COLS.map(c => c[0]).filter(k => !first.includes(k) && k !== 'outfielderBlocks');
  const out = [first];
  for (let i = 0; i < rest.length; i += 6) out.push(rest.slice(i, i + 6));
  out.push(['outfielderBlocks']);  // its header repeats "Blocked shots", so it gets a pass of its own
  // (2024/25 has no defensive blocks: drop this last pass for that season)
  return out;
})();
SC.GROUPS = ['Attack', 'Defense', 'Passing', 'Goalkeeper', 'Other'];
SC.groupBtn = g => [...document.querySelectorAll('button[type=button]')].filter(e => e.textContent.trim() === g && !e.getAttribute('role')).pop();
SC.boxes = () => [...document.querySelectorAll('input[type=checkbox]')].filter(c => !/^checkbox-[GDMF]-/.test(c.id));
SC.boxLabel = c => { const l = c.closest('label'); return (l ? l.textContent : c.parentElement.textContent).trim(); };
SC.openGroup = async g => { const b = SC.groupBtn(g); b.click(); await SC.sleep(450); if (!SC.boxes().length) { b.click(); await SC.sleep(450); } };
SC.labels = {}; // key -> label shown in the column header
SC.select = async keys => {
  for (const pass of ['off', 'on']) for (const g of SC.GROUPS) {
    await SC.openGroup(g);
    for (const c of SC.boxes()) {
      const k = c.id.split('-')[1]; SC.labels[k] = SC.boxLabel(c); const want = keys.includes(k);
      if ((pass === 'off' && c.checked && !want) || (pass === 'on' && !c.checked && want)) { c.click(); await SC.sleep(60); }
    }
  }
  for (const p of 'GDMF') { const c = document.getElementById(`checkbox-${p}-undefined`); if (c && !c.checked) { c.click(); await SC.sleep(60); } }
  [...document.querySelectorAll('button')].find(b => b.textContent.trim().toUpperCase() === 'APPLY').click();
  // wait until the table shows exactly the requested columns (the rating column may stay either way)
  const wanted = keys.filter(k => k !== 'rating').map(k => SC.labels[k]).sort().join('|');
  for (let i = 0; i < 60; i++) {
    await SC.sleep(250);
    const heads = [...SC.table().querySelectorAll('thead th')].map(t => t.textContent.trim()).slice(3).filter(h => h !== 'Average Sofascore Rating').sort().join('|');
    if (heads === wanted) { await SC.sleep(300); return; }
  }
  throw new Error('table did not switch to columns ' + keys.join(','));
};
SC.table = () => document.querySelector('table');
SC.pager = () => { const t = SC.table(); let box = t.parentElement; for (let i = 0; i < 6 && box.querySelectorAll('button').length - t.querySelectorAll('button').length < 3; i++) box = box.parentElement; return [...box.querySelectorAll('button')].filter(b => !t.contains(b)); };
SC.lastPage = () => Math.max(...SC.pager().map(b => +b.textContent.trim()).filter(n => n > 0));
SC.firstRank = () => { const td = SC.table().querySelector('tbody tr td'); return td ? +td.textContent.trim() : 0; };
SC.waitChange = async before => { for (let i = 0; i < 80; i++) { await SC.sleep(150); const r = SC.firstRank(); if (r && r !== before) return r; } throw new Error('table did not change'); };
SC.toPage1 = async () => { if (SC.firstRank() === 1) return; const b = SC.pager().find(b => b.textContent.trim() === '1'); const before = SC.firstRank(); b.click(); await SC.waitChange(before); };
SC.next = async () => { const p = SC.pager(); const b = p[p.length - 1]; const before = SC.firstRank(); b.click(); return SC.waitChange(before); };
SC.read = keys => {
  const heads = [...SC.table().querySelectorAll('thead th')].map(t => t.textContent.trim());
  const colKey = heads.map(h => h === 'Average Sofascore Rating' ? 'rating' : keys.find(k => SC.labels[k] === h) || null);
  // a column with no value on this page is hidden by Sofascore: its cells count as blank
  return [...SC.table().querySelectorAll('tbody tr')].map(tr => {
    const tds = [...tr.querySelectorAll('td')], a = tr.querySelector('a[href*="/player/"]');
    const row = { rank: +tds[0].textContent.trim(), id: a.getAttribute('href').match(/(\d+)$/)[1], name: a.textContent.trim(), team: tds[1].getAttribute('title') || '' };
    keys.forEach(k => { row[k] = ''; });
    colKey.forEach((k, i) => { if (k) row[k] = tds[i].textContent.trim(); });
    return row;
  });
};
SC.save = (tag, st) => localStorage.setItem('sc_' + tag, JSON.stringify(st));
SC.load = tag => JSON.parse(localStorage.getItem('sc_' + tag) || 'null');
SC.run = async (tag, league) => {
  const st = SC.load(tag) || { tag, league, chunk: 0, rows: {}, order: null, pages: null, error: null };
  st.error = null; SC.save(tag, st);
  try {
    for (let ci = st.chunk; ci < SC.CHUNKS.length; ci++) {
      const keys = SC.CHUNKS[ci];
      SC.status = `${tag}: pass ${ci + 1}/${SC.CHUNKS.length}, choosing columns`;
      await SC.select(keys); await SC.toPage1();
      const pages = ci === 0 ? SC.lastPage() : st.pages;
      const got = [];
      for (let p = 1; p <= pages; p++) {
        SC.status = `${tag}: pass ${ci + 1}/${SC.CHUNKS.length}, page ${p}/${pages}`;
        got.push(...SC.read(keys));
        if (p < pages) await SC.next();
      }
      if (ci === 0) {
        const ok = got.filter(r => +String(r.minutesPlayed).replace(/,/g, '') >= 900).sort((a, b) => a.rank - b.rank).slice(0, 200);
        st.order = ok.map(r => r.id);
        st.pages = Math.min(SC.lastPage(), Math.ceil(Math.max(...ok.map(r => r.rank)) / 20) + 1); // +1 page for safety with rating ties
        ok.forEach(r => { st.rows[r.id] = { name: r.name, team: r.team }; });
      }
      const byId = new Map(got.map(r => [r.id, r]));
      for (const id of st.order) {
        const r = byId.get(id); if (!r) throw new Error(`player ${id} missing in pass ${ci + 1}`);
        keys.forEach(k => { st.rows[id][k] = r[k]; });
      }
      st.chunk = ci + 1; SC.save(tag, st);
    }
    st.done = true; SC.save(tag, st); SC.status = `${tag}: done (${st.order.length} players)`;
  } catch (e) { st.error = String(e); SC.save(tag, st); SC.status = `${tag}: stopped, ${e}`; }
};
SC.csv = tag => {
  const st = SC.load(tag), q = v => /[",]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : v;
  const head = ['League', 'id', 'team', 'name', ...SC.COLS.map(c => c[1])];
  const lines = [head.map(q).join(',')];
  for (const id of st.order) { const r = st.rows[id]; lines.push([st.league, id, r.team, r.name, ...SC.COLS.map(c => (r[c[0]] ?? '').replace(/,/g, ''))].map(q).join(',')); }
  return lines.join('\n');
};
SC.download = tag => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([SC.csv(tag)], { type: 'text/csv' })); a.download = `sofascore_${tag}.csv`; document.body.appendChild(a); a.click(); a.remove(); return a.download; };
SC.gotoSeason = async label => {
  const cur = [...document.querySelectorAll('button,div')].find(e => /^\d\d\/\d\d$/.test(e.textContent.trim()) && e.children.length <= 3 && e.getBoundingClientRect().width > 0 && e.getBoundingClientRect().width < 200);
  if (cur && cur.textContent.trim() === label) return;
  let o = [...document.querySelectorAll('[role=option]')].find(o => o.textContent.trim() === label);
  if (!o) { cur.click(); await SC.sleep(800); o = [...document.querySelectorAll('[role=option]')].find(o => o.textContent.trim() === label); }
  o.click(); await SC.sleep(3500);
};
SC.openDetailed = async () => {
  const stats = [...document.querySelectorAll('a[href*="tab:stats"]')][0]; if (stats) { stats.click(); await SC.sleep(2500); }
  const d = [...document.querySelectorAll('button,[role=tab]')].find(e => e.textContent.trim() === 'Detailed'); d.click(); await SC.sleep(2500);
};
SC.start = async (league, season) => {
  const tag = `${league.replace(/ /g, '_')}_${season.replace('/', '-')}`;
  await SC.gotoSeason(season); await SC.openDetailed();
  SC.run(tag, league); return tag;
};
'collector loaded: ' + SC.CHUNKS.length + ' passes, ' + SC.CHUNKS.flat().length + ' columns';

// Broad position (G/D/M/F) of every collected player: one filtered pass per position.
SC.setPos = async only => {
  for (const p of 'GDMF') { const c = document.getElementById(`checkbox-${p}-undefined`); const want = !only || p === only; if (c && c.checked !== want) { c.click(); await SC.sleep(80); } }
  [...document.querySelectorAll('button')].find(b => b.textContent.trim().toUpperCase() === 'APPLY').click(); await SC.sleep(2500);
};
SC.positions = async tag => {
  const st = SC.load(tag); if (!st || !st.done) return; if (st.pos && Object.keys(st.pos).length === st.order.length) return;
  st.pos = {}; const want = new Set(st.order);
  await SC.select(['rating']);
  for (const p of 'GDMF') {
    SC.status = `${tag}: positions ${p}`;
    await SC.setPos(p); await SC.toPage1();
    const pages = SC.lastPage();
    for (let i = 1; i <= pages; i++) {
      for (const r of SC.read(['rating'])) if (want.has(r.id)) st.pos[r.id] = p;
      if (i < pages) await SC.next();
    }
  }
  await SC.setPos(null);
  SC.save(tag, st);
};
SC.downloadPos = tag => { const st = SC.load(tag); const csv = 'sofascore_id,position\n' + st.order.map(id => `${id},${st.pos[id] || ''}`).join('\n'); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); a.download = `sofascore_positions_${tag}.csv`; document.body.appendChild(a); a.click(); a.remove(); return a.download; };

// Collect one season for all five leagues, moving between league pages without reloading.
SC.LEAGUES = [
  ['Premier League', '/football/tournament/england/premier-league/17'],
  ['La Liga', '/football/tournament/spain/laliga/8'],
  ['Serie A', '/football/tournament/italy/serie-a/23'],
  ['Bundesliga', '/football/tournament/germany/bundesliga/35'],
  ['Ligue 1', '/football/tournament/france/ligue-1/34'],
];
SC.season = async season => {   // e.g. SC.season('24/25')
  for (const [league, path] of SC.LEAGUES) {
    const tag = `${league.replace(/ /g, '_')}_${season.replace('/', '-')}`;
    let st = SC.load(tag);
    if (!(st && st.done)) {
      SC.status = `${tag}: opening league page`;
      await window.next.router.push(path); await SC.sleep(6000);
      await SC.gotoSeason(season); await SC.openDetailed();
      await SC.run(tag, league); st = SC.load(tag);
      if (!st.done) return;
      SC.download(tag);
    }
    if (!st.pos) { await SC.positions(tag); SC.downloadPos(tag); }
  }
  SC.status = `season ${season}: all leagues done`;
};
