#!/usr/bin/env node
// Distills empirical summary statistics directly from real scientific datasets on NAS:
//   1. ANGERS 2003 Leaf Optical Properties (`angers-2003.csv`, paired R + T + PROSPECT pigments)
//   2. CABO 2018-2019 Leaf Spectra v2 (`cabo-leaf-spectra.csv`, 7,821 leaf spectra by growthform & clade)
//   3. North America 14-Species & Florida Oaks Bark Allometry (`bark-allometry-traits`)
//   4. Wytham Woods TLS Trees (`wytham-woods-tls-trees/analysis_and_figures.zip`) +
//      Zenodo Millimeter TreeQSM Cylinder Models (`tls-trees-zenodo/qsm-4557401/optimal_QSMs.zip`) +
//      Kew Wakehurst TLS QSM Inventory (`tls-trees-zenodo/qsm-20664592/wakehurst_agc.csv`)
//
// Prints deterministic JSON provenance to stdout so every constant in `@tool/earth/species/*`
// traces directly to measured NAS data.

import fs from 'node:fs'
import path from 'node:path'
import readline from 'node:readline'
import zlib from 'node:zlib'
import { execFileSync } from 'node:child_process'

const DATASETS_ROOT = '/Volumes/Data/datasets'
const KEY_WAVELENGTHS = [450, 550, 650, 700, 750, 850]

function createAccumulator() {
  return { count: 0, sum: 0, sumSq: 0, min: Infinity, max: -Infinity }
}

function pushSample(acc, value) {
  if (!Number.isFinite(value)) return
  acc.count += 1
  acc.sum += value
  acc.sumSq += value * value
  if (value < acc.min) acc.min = value
  if (value > acc.max) acc.max = value
}

function finalizeAccumulator(acc, digits = 5) {
  if (acc.count === 0) return { count: 0, mean: null, std: null, min: null, max: null }
  const mean = acc.sum / acc.count
  const variance = Math.max(0, acc.sumSq / acc.count - mean * mean)
  const factor = Math.pow(10, digits)
  const r = (v) => Math.round(v * factor) / factor
  return {
    count: acc.count,
    mean: r(mean),
    std: r(Math.sqrt(variance)),
    min: r(acc.min),
    max: r(acc.max),
  }
}

function parseCsvLine(line) {
  const fields = []
  let current = ''
  let inQuotes = false
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i]
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        current += '"'
        i += 1
      } else if (ch === '"') {
        inQuotes = false
      } else {
        current += ch
      }
    } else if (ch === '"') {
      inQuotes = true
    } else if (ch === ',') {
      fields.push(current)
      current = ''
    } else {
      current += ch
    }
  }
  fields.push(current)
  return fields
}

function toFinite(raw) {
  if (raw === undefined || raw === null) return NaN
  const trimmed = String(raw).trim()
  if (trimmed === '' || trimmed === 'NA' || trimmed === 'NaN' || trimmed === '-') return NaN
  const n = Number(trimmed)
  return Number.isFinite(n) ? n : NaN
}

// ---------------------------------------------------------------------------
// 1. ANGERS 2003 Paired Reflectance, Transmittance & PROSPECT Biophysical Data
// ---------------------------------------------------------------------------
function analyzeAngers() {
  const filePath = path.join(DATASETS_ROOT, 'angers-leaf-optical-properties', 'angers-2003.csv')
  const raw = fs.readFileSync(filePath, 'utf8')
  const lines = raw.split(/\r?\n/)
  const header = parseCsvLine(lines[0].replace(/^\uFEFF/, ''))

  const colIndex = new Map()
  header.forEach((name, idx) => colIndex.set(name.trim(), idx))

  const idxCab = colIndex.get('Chlorophyll_a+b ( g/cm )')
  const idxCar = colIndex.get('Carotenoid ( g/cm )')
  const idxCw = colIndex.get('Equivalent Water Thickness (g/cm )')
  const idxCm = colIndex.get('Leaf mass per area (g/cm )')
  const idxN = colIndex.get('Structure parameter')
  const idxLatin = colIndex.get('Latin Name')
  const idxType = colIndex.get('Measurement_type')
  const idxSample = colIndex.get('Sample_#')

  const wlCols = new Map()
  for (const wl of KEY_WAVELENGTHS) {
    wlCols.set(wl, colIndex.get(String(wl)))
  }

  const reflectanceBands = Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()]))
  const transmittanceBands = Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()]))
  const pigments = {
    chlorophyll_ab_ug_cm2: createAccumulator(),
    carotenoid_ug_cm2: createAccumulator(),
    water_thickness_g_cm2: createAccumulator(),
    dry_matter_g_cm2: createAccumulator(),
    structure_parameter_n: createAccumulator(),
  }

  // Group paired reflectance + transmittance by Sample_# to verify R + T <= 1.0
  // and extract clade-specific reference averages (oak, waxy evergreen, silvery pubescent, legume).
  const bySample = new Map()
  const groupDefs = {
    quercus_broadleaf: /Quercus/i,
    waxy_evergreen_shrub: /Viburnum tinus|Prunus laurocerasus|Prunus lusitanica|Ligustrum|Hedera/i,
    pubescent_silvery_leaf: /Populus alba|Tilia tomentosa|Salix atrocinerea/i,
    fabaceae_legume: /Robinia/i,
  }
  const groupStats = {}
  for (const key of Object.keys(groupDefs)) {
    groupStats[key] = {
      reflectance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()])),
      transmittance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()])),
      chlorophyll_ab_ug_cm2: createAccumulator(),
      water_thickness_g_cm2: createAccumulator(),
      dry_matter_g_cm2: createAccumulator(),
      structure_parameter_n: createAccumulator(),
    }
  }

  let reflectanceRows = 0
  let transmittanceRows = 0

  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i]
    if (!line || line.trim() === '') continue
    const cols = parseCsvLine(line)
    const mtype = (cols[idxType] || '').trim().toLowerCase()
    if (mtype !== 'reflectance' && mtype !== 'transmittance') continue

    const sampleId = (cols[idxSample] || '').trim()
    const latin = (cols[idxLatin] || '').trim()
    const cab = toFinite(cols[idxCab])
    const car = toFinite(cols[idxCar])
    const cw = toFinite(cols[idxCw])
    const cm = toFinite(cols[idxCm])
    const nStruct = toFinite(cols[idxN])

    if (mtype === 'reflectance') {
      reflectanceRows += 1
      pushSample(pigments.chlorophyll_ab_ug_cm2, cab)
      pushSample(pigments.carotenoid_ug_cm2, car)
      pushSample(pigments.water_thickness_g_cm2, cw)
      pushSample(pigments.dry_matter_g_cm2, cm)
      pushSample(pigments.structure_parameter_n, nStruct)
    } else {
      transmittanceRows += 1
    }

    const entry = bySample.get(sampleId) || { latin, r: {}, t: {} }
    for (const wl of KEY_WAVELENGTHS) {
      const val = toFinite(cols[wlCols.get(wl)])
      if (!Number.isFinite(val)) continue
      if (mtype === 'reflectance') {
        pushSample(reflectanceBands[wl], val)
        entry.r[wl] = val
      } else {
        pushSample(transmittanceBands[wl], val)
        entry.t[wl] = val
      }
    }
    bySample.set(sampleId, entry)

    for (const [gKey, regex] of Object.entries(groupDefs)) {
      if (!regex.test(latin)) continue
      const bucket = groupStats[gKey]
      if (mtype === 'reflectance') {
        pushSample(bucket.chlorophyll_ab_ug_cm2, cab)
        pushSample(bucket.water_thickness_g_cm2, cw)
        pushSample(bucket.dry_matter_g_cm2, cm)
        pushSample(bucket.structure_parameter_n, nStruct)
      }
      for (const wl of KEY_WAVELENGTHS) {
        const val = toFinite(cols[wlCols.get(wl)])
        if (Number.isFinite(val)) {
          pushSample(bucket[mtype][wl], val)
        }
      }
    }
  }

  let pairedSamples = 0
  let maxEnergySum = 0
  const energySumByWl = Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()]))
  for (const sample of bySample.values()) {
    if (sample.r[550] !== undefined && sample.t[550] !== undefined) {
      pairedSamples += 1
      for (const wl of KEY_WAVELENGTHS) {
        if (sample.r[wl] !== undefined && sample.t[wl] !== undefined) {
          const sum = sample.r[wl] + sample.t[wl]
          pushSample(energySumByWl[wl], sum)
          if (sum > maxEnergySum) maxEnergySum = sum
        }
      }
    }
  }

  const groupsOut = {}
  for (const [gKey, bucket] of Object.entries(groupStats)) {
    groupsOut[gKey] = {
      reflectance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(bucket.reflectance[wl])])),
      transmittance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(bucket.transmittance[wl])])),
      chlorophyll_ab_ug_cm2: finalizeAccumulator(bucket.chlorophyll_ab_ug_cm2, 3),
      water_thickness_g_cm2: finalizeAccumulator(bucket.water_thickness_g_cm2, 5),
      dry_matter_g_cm2: finalizeAccumulator(bucket.dry_matter_g_cm2, 5),
      structure_parameter_n: finalizeAccumulator(bucket.structure_parameter_n, 4),
    }
  }

  return {
    source_file: filePath,
    reflectance_rows: reflectanceRows,
    transmittance_rows: transmittanceRows,
    paired_samples: pairedSamples,
    max_observed_r_plus_t: Math.round(maxEnergySum * 100000) / 100000,
    reflectance_by_wavelength: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(reflectanceBands[wl])])),
    transmittance_by_wavelength: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(transmittanceBands[wl])])),
    r_plus_t_by_wavelength: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(energySumByWl[wl])])),
    biophysical_traits: {
      chlorophyll_ab_ug_cm2: finalizeAccumulator(pigments.chlorophyll_ab_ug_cm2, 3),
      carotenoid_ug_cm2: finalizeAccumulator(pigments.carotenoid_ug_cm2, 3),
      water_thickness_g_cm2: finalizeAccumulator(pigments.water_thickness_g_cm2, 5),
      dry_matter_g_cm2: finalizeAccumulator(pigments.dry_matter_g_cm2, 5),
      structure_parameter_n: finalizeAccumulator(pigments.structure_parameter_n, 4),
    },
    functional_groups: groupsOut,
  }
}

// ---------------------------------------------------------------------------
// 2. CABO 2018-2019 Leaf Spectra v2 (7,821 leaf spectra)
// ---------------------------------------------------------------------------
async function analyzeCabo() {
  const filePath = path.join(DATASETS_ROOT, 'cabo-leaf-spectra', 'cabo-leaf-spectra.csv')
  const rl = readline.createInterface({
    input: fs.createReadStream(filePath, { encoding: 'utf8' }),
    crlfDelay: Infinity,
  })

  let lineIndex = 0
  let idxEwt = -1
  let idxLma = -1
  let idxChlA = -1
  let idxChlB = -1
  let idxCar = -1
  let idxFamily = -1
  let idxGenus = -1
  let idxGrowthform = -1
  let idxFunctional = -1
  const wlCols = new Map()

  const makeBucket = () => ({
    sample_count: 0,
    reflectance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()])),
    transmittance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()])),
    absorptance: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [wl, createAccumulator()])),
    ewt_g_cm2: createAccumulator(),
    lma_g_cm2: createAccumulator(),
    chlorophyll_ab_ug_cm2: createAccumulator(),
    carotenoid_ug_cm2: createAccumulator(),
  })

  const overall = makeBucket()
  const byGrowthform = new Map()
  const byClade = new Map([
    ['Pinaceae', makeBucket()],
    ['Pinus', makeBucket()],
    ['Abies', makeBucket()],
    ['Tsuga_Picea', makeBucket()],
    ['Quercus', makeBucket()],
    ['Ericaceae', makeBucket()],
    ['Fabaceae', makeBucket()],
    ['Asteraceae', makeBucket()],
    ['Fern_Pteridium', makeBucket()],
  ])

  let idxSampleId = -1
  // Buffer rows per sample_id so each (Absorptance, Transmittance, Reflectance) triplet is
  // unambiguously separated using energy conservation (A + T + R == 1.0) and blue-band physics
  // (A_450 >> R_450 > T_450).
  const bySample = new Map()

  for await (const line of rl) {
    if (lineIndex === 0) {
      const header = line.replace(/^\uFEFF/, '').split(',')
      const colMap = new Map()
      header.forEach((name, idx) => colMap.set(name.trim(), idx))
      idxEwt = colMap.get('EWT') ?? -1
      idxLma = colMap.get('LMA') ?? -1
      idxChlA = colMap.get('chlA_area') ?? -1
      idxChlB = colMap.get('chlB_area') ?? -1
      idxCar = colMap.get('car_area') ?? -1
      idxFamily = colMap.get('family') ?? -1
      idxGenus = colMap.get('genus') ?? -1
      idxGrowthform = colMap.get('growthform') ?? -1
      idxFunctional = colMap.get('functionalgroup') ?? -1
      idxSampleId = colMap.get('sample_id') ?? -1
      for (const wl of KEY_WAVELENGTHS) {
        wlCols.set(wl, colMap.get(String(wl)) ?? -1)
      }
      lineIndex += 1
      continue
    }
    lineIndex += 1
    if (!line) continue
    const cols = line.split(',')
    const sampleId = (cols[idxSampleId] || `row-${lineIndex}`).trim()
    const spectra = {}
    for (const wl of KEY_WAVELENGTHS) {
      spectra[wl] = toFinite(cols[wlCols.get(wl)])
    }
    let entry = bySample.get(sampleId)
    if (!entry) {
      entry = {
        growthform: (cols[idxGrowthform] || '').trim().toLowerCase(),
        family: (cols[idxFamily] || '').trim(),
        genus: (cols[idxGenus] || '').trim(),
        functional: (cols[idxFunctional] || '').trim().toLowerCase(),
        // CABO area traits are in kg/m^2: * 0.1 -> g/cm^2, * 1e5 -> ug/cm^2
        ewt: toFinite(cols[idxEwt]),
        lma: toFinite(cols[idxLma]),
        chlA: toFinite(cols[idxChlA]),
        chlB: toFinite(cols[idxChlB]),
        car: toFinite(cols[idxCar]),
        rows: [],
      }
      bySample.set(sampleId, entry)
    }
    entry.rows.push(spectra)
  }

  let tripletSamples = 0
  let singleReflectanceSamples = 0
  const recordSample = (bucket, entry, refl, trans, absorp) => {
    bucket.sample_count += 1
    for (const wl of KEY_WAVELENGTHS) {
      if (refl && Number.isFinite(refl[wl])) pushSample(bucket.reflectance[wl], refl[wl])
      if (trans && Number.isFinite(trans[wl])) pushSample(bucket.transmittance[wl], trans[wl])
      if (absorp && Number.isFinite(absorp[wl])) pushSample(bucket.absorptance[wl], absorp[wl])
    }
    if (Number.isFinite(entry.ewt)) pushSample(bucket.ewt_g_cm2, entry.ewt * 0.1)
    if (Number.isFinite(entry.lma)) pushSample(bucket.lma_g_cm2, entry.lma * 0.1)
    if (Number.isFinite(entry.chlA) && Number.isFinite(entry.chlB)) {
      pushSample(bucket.chlorophyll_ab_ug_cm2, (entry.chlA + entry.chlB) * 1e5)
    }
    if (Number.isFinite(entry.car)) {
      pushSample(bucket.carotenoid_ug_cm2, entry.car * 1e5)
    }
  }

  for (const entry of bySample.values()) {
    let refl = null
    let trans = null
    let absorp = null
    // Deduplicate identical rows (1,908 CABO samples carry a duplicate reflectance row)
    const uniqueRows = []
    for (const row of entry.rows) {
      const isDup = uniqueRows.some(
        (existing) =>
          Math.abs((existing[450] || 0) - (row[450] || 0)) < 1e-6 &&
          Math.abs((existing[550] || 0) - (row[550] || 0)) < 1e-6 &&
          Math.abs((existing[750] || 0) - (row[750] || 0)) < 1e-6,
      )
      if (!isDup) uniqueRows.push(row)
    }

    if (uniqueRows.length >= 3) {
      const triplet = uniqueRows.slice(0, 3)
      const sortedBy450 = [...triplet].sort((a, b) => (a[450] || 0) - (b[450] || 0))
      const sum550 = (triplet[0][550] || 0) + (triplet[1][550] || 0) + (triplet[2][550] || 0)
      if (Math.abs(sum550 - 1.0) < 0.08 && (sortedBy450[2][450] || 0) > 0.4) {
        // Physics: at 450 nm chlorophyll absorbs strongly (A > 0.5), cuticle reflects (~0.04-0.08),
        // and transmittance is smallest (T ~ 0.005-0.03).
        trans = sortedBy450[0]
        refl = sortedBy450[1]
        absorp = sortedBy450[2]
        tripletSamples += 1
      }
    } else if (uniqueRows.length === 1) {
      if ((uniqueRows[0][450] || 0) < 0.35 && (uniqueRows[0][750] || 0) > 0.25) {
        refl = uniqueRows[0]
        singleReflectanceSamples += 1
      }
    }
    if (!refl) continue

    recordSample(overall, entry, refl, trans, absorp)
    if (entry.growthform) {
      if (!byGrowthform.has(entry.growthform)) byGrowthform.set(entry.growthform, makeBucket())
      recordSample(byGrowthform.get(entry.growthform), entry, refl, trans, absorp)
    }
    if (entry.family === 'Pinaceae') recordSample(byClade.get('Pinaceae'), entry, refl, trans, absorp)
    if (entry.genus === 'Pinus') recordSample(byClade.get('Pinus'), entry, refl, trans, absorp)
    if (entry.genus === 'Abies') recordSample(byClade.get('Abies'), entry, refl, trans, absorp)
    if (entry.genus === 'Tsuga' || entry.genus === 'Picea') {
      recordSample(byClade.get('Tsuga_Picea'), entry, refl, trans, absorp)
    }
    if (entry.genus === 'Quercus') recordSample(byClade.get('Quercus'), entry, refl, trans, absorp)
    if (entry.family === 'Ericaceae') recordSample(byClade.get('Ericaceae'), entry, refl, trans, absorp)
    if (entry.family === 'Fabaceae') recordSample(byClade.get('Fabaceae'), entry, refl, trans, absorp)
    if (entry.family === 'Asteraceae') recordSample(byClade.get('Asteraceae'), entry, refl, trans, absorp)
    if (entry.functional === 'fern' || entry.family === 'Dennstaedtiaceae' || entry.genus === 'Pteridium') {
      recordSample(byClade.get('Fern_Pteridium'), entry, refl, trans, absorp)
    }
  }

  const formatBucket = (bucket) => ({
    sample_count: bucket.sample_count,
    reflectance_by_wavelength: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(bucket.reflectance[wl])])),
    transmittance_by_wavelength: Object.fromEntries(KEY_WAVELENGTHS.map((wl) => [`${wl}nm`, finalizeAccumulator(bucket.transmittance[wl])])),
    ewt_g_cm2: finalizeAccumulator(bucket.ewt_g_cm2, 5),
    lma_g_cm2: finalizeAccumulator(bucket.lma_g_cm2, 5),
    chlorophyll_ab_ug_cm2: finalizeAccumulator(bucket.chlorophyll_ab_ug_cm2, 3),
    carotenoid_ug_cm2: finalizeAccumulator(bucket.carotenoid_ug_cm2, 3),
  })

  return {
    source_file: filePath,
    total_csv_rows: lineIndex - 1,
    triplet_atr_samples: tripletSamples,
    single_reflectance_samples: singleReflectanceSamples,
    overall: formatBucket(overall),
    by_growthform: Object.fromEntries([...byGrowthform.entries()].map(([k, v]) => [k, formatBucket(v)])),
    by_clade: Object.fromEntries([...byClade.entries()].map(([k, v]) => [k, formatBucket(v)])),
  }
}

// ---------------------------------------------------------------------------
// 3. Bark Allometry Traits (North America 14-Species + Florida Oaks)
// ---------------------------------------------------------------------------
function analyzeBarkAllometry() {
  const naPath = path.join(DATASETS_ROOT, 'bark-allometry-traits', 'north-america-14spp', 'allometry_dataset.csv')
  const naLines = fs.readFileSync(naPath, 'utf8').split(/\r?\n/)
  const coniferBarkRatio = createAccumulator()
  const broadleafBarkRatio = createAccumulator()
  const coniferSapwoodRatio = createAccumulator()
  const broadleafSapwoodRatio = createAccumulator()
  const coniferGenera = /^(Abies|Pinus|Picea|Thuja|Tsuga|Larix)/i

  for (let i = 1; i < naLines.length; i += 1) {
    const line = naLines[i]
    if (!line || line.trim() === '') continue
    const cols = parseCsvLine(line)
    const species = (cols[3] || '').trim()
    const dbh = toFinite(cols[4])
    const bark = toFinite(cols[5])
    const sapwood = toFinite(cols[6])
    if (!Number.isFinite(dbh) || dbh <= 0) continue
    const isConifer = coniferGenera.test(species)
    if (Number.isFinite(bark) && bark > 0) {
      pushSample(isConifer ? coniferBarkRatio : broadleafBarkRatio, bark / dbh)
    }
    if (Number.isFinite(sapwood) && sapwood > 0) {
      pushSample(isConifer ? coniferSapwoodRatio : broadleafSapwoodRatio, sapwood / (dbh * 0.5))
    }
  }

  const oakPath = path.join(DATASETS_ROOT, 'bark-allometry-traits', 'florida-oaks', 'bark_thickness_data.csv')
  const oakLines = fs.readFileSync(oakPath, 'utf8').split(/\r?\n/)
  const oakBarkRatio = createAccumulator()
  for (let i = 1; i < oakLines.length; i += 1) {
    const line = oakLines[i]
    if (!line || line.trim() === '') continue
    const cols = parseCsvLine(line)
    const diamCm = toFinite(cols[6])
    const tbMeanMm = toFinite(cols[22])
    if (Number.isFinite(diamCm) && diamCm > 0 && Number.isFinite(tbMeanMm) && tbMeanMm > 0) {
      pushSample(oakBarkRatio, (tbMeanMm * 0.1) / diamCm)
    }
  }

  return {
    north_america_14spp_file: naPath,
    conifer_bark_to_dbh_ratio: finalizeAccumulator(coniferBarkRatio, 5),
    broadleaf_bark_to_dbh_ratio: finalizeAccumulator(broadleafBarkRatio, 5),
    conifer_sapwood_to_radius_ratio: finalizeAccumulator(coniferSapwoodRatio, 4),
    broadleaf_sapwood_to_radius_ratio: finalizeAccumulator(broadleafSapwoodRatio, 4),
    florida_oaks_file: oakPath,
    oak_bark_to_dbh_ratio: finalizeAccumulator(oakBarkRatio, 5),
  }
}

// ---------------------------------------------------------------------------
// 4. Wytham Woods Millimeter TLS Inventory + Kew Wakehurst + TreeQSM .mat Parser
// ---------------------------------------------------------------------------
function analyzeWythamAndWakehurst() {
  const wythamZip = path.join(DATASETS_ROOT, 'wytham-woods-tls-trees', 'analysis_and_figures.zip')
  const treesCsv = execFileSync('unzip', ['-p', wythamZip, 'analysis_and_figures/trees_summary.csv'], {
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
  })
  const lines = treesCsv.split(/\r?\n/)
  const header = parseCsvLine(lines[0])
  const idx = new Map(header.map((h, i) => [h.trim(), i]))

  const dbhAcc = createAccumulator()
  const heightAcc = createAccumulator()
  const crownRadiusAcc = createAccumulator()
  const crownRadiusRatioAcc = createAccumulator()
  const slendernessAcc = createAccumulator()
  const qsmVolumeAcc = createAccumulator()
  const branchFractionByClass = {
    d0_25mm: createAccumulator(),
    d25_50mm: createAccumulator(),
    d50_75mm: createAccumulator(),
    d75_100mm: createAccumulator(),
    d100_200mm: createAccumulator(),
    d200_500mm: createAccumulator(),
    d500_1000mm: createAccumulator(),
  }

  // Ordinary least squares for log(Vol) = a + b * log(DBH^2 * H)
  let regN = 0
  let sumX = 0
  let sumY = 0
  let sumXX = 0
  let sumXY = 0

  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i]
    if (!line || line.trim() === '') continue
    const cols = parseCsvLine(line)
    const dead = (cols[idx.get('Dead')] || '').trim()
    if (dead === 'Y') continue

    const dbh = toFinite(cols[idx.get('DBH_TLS_[m]')])
    const height = toFinite(cols[idx.get('Hgt_pts_[m]')])
    const crownArea = toFinite(cols[idx.get('VerticalCrownProjectedArea_pts_[m2]')])
    const vol = toFinite(cols[idx.get('Vol_QSM_avg_[m3]')])

    if (Number.isFinite(dbh) && dbh > 0.02) pushSample(dbhAcc, dbh)
    if (Number.isFinite(height) && height > 1.5) pushSample(heightAcc, height)
    if (Number.isFinite(crownArea) && crownArea > 0.1 && Number.isFinite(height) && height > 1.5) {
      const crownRadius = Math.sqrt(crownArea / Math.PI)
      pushSample(crownRadiusAcc, crownRadius)
      pushSample(crownRadiusRatioAcc, crownRadius / height)
    }
    if (Number.isFinite(dbh) && dbh > 0.02 && Number.isFinite(height) && height > 1.5) {
      pushSample(slendernessAcc, height / dbh)
    }
    if (Number.isFinite(vol) && vol > 0.001) {
      pushSample(qsmVolumeAcc, vol)
      const classCols = [
        ['d0_25mm', 'Vol_QSM_D0_25mm_avg_[m3]'],
        ['d25_50mm', 'Vol_QSM_D25_50mm_avg_[m3]'],
        ['d50_75mm', 'Vol_QSM_D50_75mm_avg_[m3]'],
        ['d75_100mm', 'Vol_QSM_D75_100mm_avg_[m3]'],
        ['d100_200mm', 'Vol_QSM_D100_200mm_avg_[m3]'],
        ['d200_500mm', 'Vol_QSM_D200_500mm_avg_[m3]'],
        ['d500_1000mm', 'Vol_QSM_D500_1000mm_avg_[m3]'],
      ]
      for (const [key, colName] of classCols) {
        const vClass = toFinite(cols[idx.get(colName)])
        if (Number.isFinite(vClass) && vClass >= 0) {
          pushSample(branchFractionByClass[key], vClass / vol)
        }
      }
      if (Number.isFinite(dbh) && dbh > 0.02 && Number.isFinite(height) && height > 1.5) {
        const x = Math.log(dbh * dbh * height)
        const y = Math.log(vol)
        regN += 1
        sumX += x
        sumY += y
        sumXX += x * x
        sumXY += x * y
      }
    }
  }

  const allometrySlope =
    regN > 2 ? (regN * sumXY - sumX * sumY) / (regN * sumXX - sumX * sumX) : null

  // Kew Wakehurst 2,480 TLS QSM trees for conifer vs broadleaf slenderness & crown-spring ratios
  const wakePath = path.join(DATASETS_ROOT, 'tls-trees-zenodo', 'qsm-20664592', 'wakehurst_agc.csv')
  const wakeLines = fs.readFileSync(wakePath, 'utf8').split(/\r?\n/)
  const wakeStats = {
    conifer: {
      slenderness: createAccumulator(),
      crown_spring_ratio: createAccumulator(),
      crown_to_total_volume_ratio: createAccumulator(),
    },
    broadleaf: {
      slenderness: createAccumulator(),
      crown_spring_ratio: createAccumulator(),
      crown_to_total_volume_ratio: createAccumulator(),
    },
  }
  for (let i = 1; i < wakeLines.length; i += 1) {
    const line = wakeLines[i]
    if (!line || line.trim() === '') continue
    const cols = parseCsvLine(line)
    const cls = (cols[4] || '').trim().toLowerCase()
    if (cls !== 'conifer' && cls !== 'broadleaf') continue
    const dbh = toFinite(cols[9])
    const height = toFinite(cols[11])
    const totalVol = toFinite(cols[12])
    const spring = toFinite(cols[21])
    const crownVol = toFinite(cols[22])
    if (Number.isFinite(dbh) && dbh > 0.05 && Number.isFinite(height) && height > 2.0) {
      pushSample(wakeStats[cls].slenderness, height / dbh)
    }
    if (Number.isFinite(spring) && spring >= 0 && Number.isFinite(height) && height > 2.0 && spring <= height) {
      pushSample(wakeStats[cls].crown_spring_ratio, spring / height)
    }
    if (Number.isFinite(totalVol) && totalVol > 0.05 && Number.isFinite(crownVol) && crownVol >= 0 && crownVol <= totalVol * 1.5) {
      pushSample(wakeStats[cls].crown_to_total_volume_ratio, Math.min(1.0, crownVol / totalVol))
    }
  }

  return {
    wytham_source_archive: wythamZip,
    wytham_live_trees: {
      dbh_meters: finalizeAccumulator(dbhAcc, 4),
      height_meters: finalizeAccumulator(heightAcc, 3),
      crown_radius_meters: finalizeAccumulator(crownRadiusAcc, 3),
      crown_radius_to_height_ratio: finalizeAccumulator(crownRadiusRatioAcc, 4),
      slenderness_height_to_dbh: finalizeAccumulator(slendernessAcc, 2),
      qsm_volume_m3: finalizeAccumulator(qsmVolumeAcc, 4),
      volume_allometry_exponent_dbh2h: allometrySlope !== null ? Math.round(allometrySlope * 10000) / 10000 : null,
      branch_diameter_volume_fractions: Object.fromEntries(
        Object.entries(branchFractionByClass).map(([k, acc]) => [k, finalizeAccumulator(acc, 4)]),
      ),
    },
    wakehurst_source_file: wakePath,
    wakehurst_qsm: {
      conifer: {
        slenderness_height_to_dbh: finalizeAccumulator(wakeStats.conifer.slenderness, 2),
        crown_spring_to_height_ratio: finalizeAccumulator(wakeStats.conifer.crown_spring_ratio, 4),
        crown_to_total_volume_ratio: finalizeAccumulator(wakeStats.conifer.crown_to_total_volume_ratio, 4),
      },
      broadleaf: {
        slenderness_height_to_dbh: finalizeAccumulator(wakeStats.broadleaf.slenderness, 2),
        crown_spring_to_height_ratio: finalizeAccumulator(wakeStats.broadleaf.crown_spring_ratio, 4),
        crown_to_total_volume_ratio: finalizeAccumulator(wakeStats.broadleaf.crown_to_total_volume_ratio, 4),
      },
    },
  }
}

// ---------------------------------------------------------------------------
// 5. MATLAB v5 Binary Reader for Millimeter TreeQSM Cylinder Networks
// ---------------------------------------------------------------------------
function readMatElement(buf, offset) {
  if (offset + 8 > buf.length) return null
  const word0 = buf.readUInt32LE(offset)
  const smallBytes = (word0 >>> 16) & 0xffff
  let dataType
  let numBytes
  let dataStart
  let nextOffset
  if (smallBytes !== 0) {
    dataType = word0 & 0xffff
    numBytes = smallBytes
    dataStart = offset + 4
    nextOffset = offset + 8
  } else {
    dataType = word0
    numBytes = buf.readUInt32LE(offset + 4)
    dataStart = offset + 8
    nextOffset = dataStart + numBytes
    if (dataType !== 15) {
      nextOffset = (nextOffset + 7) & ~7
    }
  }
  return {
    dataType,
    numBytes,
    data: buf.subarray(dataStart, dataStart + numBytes),
    nextOffset,
  }
}

function decodeNumericTypedArray(dataType, data) {
  const out = []
  switch (dataType) {
    case 1: // miINT8
      for (let i = 0; i < data.length; i += 1) out.push(data.readInt8(i))
      break
    case 2: // miUINT8
      for (let i = 0; i < data.length; i += 1) out.push(data.readUInt8(i))
      break
    case 3: // miINT16
      for (let i = 0; i + 2 <= data.length; i += 2) out.push(data.readInt16LE(i))
      break
    case 4: // miUINT16
      for (let i = 0; i + 2 <= data.length; i += 2) out.push(data.readUInt16LE(i))
      break
    case 5: // miINT32
      for (let i = 0; i + 4 <= data.length; i += 4) out.push(data.readInt32LE(i))
      break
    case 6: // miUINT32
      for (let i = 0; i + 4 <= data.length; i += 4) out.push(data.readUInt32LE(i))
      break
    case 7: // miSINGLE
      for (let i = 0; i + 4 <= data.length; i += 4) out.push(data.readFloatLE(i))
      break
    case 9: // miDOUBLE
      for (let i = 0; i + 8 <= data.length; i += 8) out.push(data.readDoubleLE(i))
      break
    default:
      break
  }
  return out
}

function parseMatMatrix(buf) {
  let off = 0
  const flagsEl = readMatElement(buf, off)
  if (!flagsEl || flagsEl.data.length < 8) return null
  const arrayClass = flagsEl.data.readUInt32LE(0) & 0xff
  off = flagsEl.nextOffset

  const dimsEl = readMatElement(buf, off)
  if (!dimsEl) return null
  const dims = decodeNumericTypedArray(dimsEl.dataType, dimsEl.data)
  off = dimsEl.nextOffset

  const nameEl = readMatElement(buf, off)
  if (!nameEl) return null
  const name = nameEl.data.toString('ascii').replace(/\0+$/, '')
  off = nameEl.nextOffset

  // mxSTRUCT_CLASS === 2
  if (arrayClass === 2) {
    const fieldNameLenEl = readMatElement(buf, off)
    if (!fieldNameLenEl) return null
    const fieldNameLen = decodeNumericTypedArray(fieldNameLenEl.dataType, fieldNameLenEl.data)[0] || 32
    off = fieldNameLenEl.nextOffset

    const fieldNamesEl = readMatElement(buf, off)
    if (!fieldNamesEl) return null
    const numFields = Math.floor(fieldNamesEl.numBytes / fieldNameLen)
    const fieldNames = []
    for (let f = 0; f < numFields; f += 1) {
      const slice = fieldNamesEl.data.subarray(f * fieldNameLen, (f + 1) * fieldNameLen)
      const zero = slice.indexOf(0)
      fieldNames.push((zero >= 0 ? slice.subarray(0, zero) : slice).toString('ascii'))
    }
    off = fieldNamesEl.nextOffset

    const totalElements = dims.reduce((a, b) => a * b, 1)
    const items = []
    for (let e = 0; e < totalElements; e += 1) {
      const obj = {}
      for (let f = 0; f < numFields; f += 1) {
        const subEl = readMatElement(buf, off)
        if (!subEl) break
        off = subEl.nextOffset
        if (subEl.dataType === 14) {
          obj[fieldNames[f]] = parseMatMatrix(subEl.data)
        }
      }
      items.push(obj)
    }
    return { kind: 'struct', name, dims, value: totalElements === 1 ? items[0] : items }
  }

  // Numeric arrays: mxDOUBLE(6), mxSINGLE(7), mxINT8(8)..mxUINT32(13)
  if (arrayClass >= 6 && arrayClass <= 13) {
    const realEl = readMatElement(buf, off)
    if (!realEl) return null
    const values = decodeNumericTypedArray(realEl.dataType, realEl.data)
    return { kind: 'numeric', name, dims, values }
  }

  return { kind: 'other', name, dims, arrayClass }
}

function parseTreeQsmMat(matBuf) {
  let off = 128
  while (off + 8 <= matBuf.length) {
    const el = readMatElement(matBuf, off)
    if (!el) break
    off = el.nextOffset
    if (el.dataType === 15) {
      const inflated = zlib.inflateSync(el.data)
      const inner = readMatElement(inflated, 0)
      if (inner && inner.dataType === 14) {
        const parsed = parseMatMatrix(inner.data)
        if (parsed && parsed.name === 'qsm' && parsed.kind === 'struct') {
          return parsed.value
        }
      }
    }
  }
  return null
}

// Solve r_parent^alpha = sum(r_child_i^alpha) on [1.05, 4.0] by bisection.
function solveMurrayExponent(parentRadius, childRadii) {
  if (!(parentRadius > 0) || childRadii.length < 2) return NaN
  const ratios = childRadii.map((r) => r / parentRadius).filter((u) => u > 0.05 && u < 0.995)
  if (ratios.length < 2) return NaN
  const f = (alpha) => ratios.reduce((acc, u) => acc + Math.pow(u, alpha), 0) - 1.0
  let lo = 1.05
  let hi = 4.5
  const fLo = f(lo)
  const fHi = f(hi)
  if (fLo <= 0 || fHi >= 0) return NaN
  for (let iter = 0; iter < 32; iter += 1) {
    const mid = 0.5 * (lo + hi)
    if (f(mid) > 0) {
      lo = mid
    } else {
      hi = mid
    }
  }
  return 0.5 * (lo + hi)
}

function analyzeOptimalQsms() {
  const zipPath = path.join(DATASETS_ROOT, 'tls-trees-zenodo', 'qsm-4557401', 'optimal_QSMs.zip')
  const listOut = execFileSync('unzip', ['-Z1', zipPath], { encoding: 'utf8' })
  const matFiles = listOut
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter((s) => s.endsWith('.mat'))
    .sort()

  const makeQsmGroup = () => ({
    tree_count: 0,
    cylinder_count: 0,
    bifurcation_angle_degrees: createAccumulator(),
    murray_taper_exponent: createAccumulator(),
    area_preservation_ratio: createAccumulator(),
    child_to_parent_radius_ratio: createAccumulator(),
    max_branch_order: createAccumulator(),
    order_radius_decay_ratio: createAccumulator(),
  })

  const allStats = makeQsmGroup()
  const coniferStats = makeQsmGroup()
  const broadleafStats = makeQsmGroup()

  for (const fileName of matFiles) {
    const isConifer = /^(PSYL|LXDC)/i.test(fileName)
    const matBuf = execFileSync('unzip', ['-p', zipPath, fileName], { maxBuffer: 16 * 1024 * 1024 })
    const qsmRoot = parseTreeQsmMat(matBuf)
    if (!qsmRoot) continue
    const qsm = Array.isArray(qsmRoot) ? qsmRoot[0] : qsmRoot
    const cyl = qsm?.cylinder?.value
    if (!cyl || !cyl.radius || !cyl.parent || !cyl.axis || !cyl.BranchOrder) continue

    const radii = cyl.radius.values
    const parents = cyl.parent.values
    const orders = cyl.BranchOrder.values
    const axis = cyl.axis.values
    const n = radii.length
    if (n < 10 || axis.length < n * 3) continue

    // MATLAB stores N x 3 column-major: axis[i], axis[i + n], axis[i + 2*n]
    const childrenByParent = new Map()
    let maxOrder = 0
    const orderRadiusSum = new Map()
    const orderRadiusCount = new Map()

    for (let i = 0; i < n; i += 1) {
      const p1 = parents[i] - 1 // 1-based to 0-based
      const ord = orders[i]
      if (ord > maxOrder) maxOrder = ord
      orderRadiusSum.set(ord, (orderRadiusSum.get(ord) || 0) + radii[i])
      orderRadiusCount.set(ord, (orderRadiusCount.get(ord) || 0) + 1)
      if (p1 >= 0 && p1 < n) {
        let list = childrenByParent.get(p1)
        if (!list) {
          list = []
          childrenByParent.set(p1, list)
        }
        list.push(i)
      }
    }

    const targets = [allStats, isConifer ? coniferStats : broadleafStats]
    for (const g of targets) {
      g.tree_count += 1
      g.cylinder_count += n
      pushSample(g.max_branch_order, maxOrder)
      if (orderRadiusCount.get(0) > 0 && orderRadiusCount.get(1) > 0) {
        const mean0 = orderRadiusSum.get(0) / orderRadiusCount.get(0)
        const mean1 = orderRadiusSum.get(1) / orderRadiusCount.get(1)
        if (mean0 > 0) pushSample(g.order_radius_decay_ratio, mean1 / mean0)
      }
    }

    for (const [pIdx, children] of childrenByParent.entries()) {
      const pRad = radii[pIdx]
      const pOrd = orders[pIdx]
      const pax = axis[pIdx]
      const pay = axis[pIdx + n]
      const paz = axis[pIdx + 2 * n]
      const pNorm = Math.hypot(pax, pay, paz)

      // Bifurcation angles where a child enters a higher branch order (true lateral/fork branch)
      for (const cIdx of children) {
        const cOrd = orders[cIdx]
        if (cOrd > pOrd && pNorm > 1e-6) {
          const cax = axis[cIdx]
          const cay = axis[cIdx + n]
          const caz = axis[cIdx + 2 * n]
          const cNorm = Math.hypot(cax, cay, caz)
          if (cNorm > 1e-6) {
            const dot = Math.max(-1, Math.min(1, (pax * cax + pay * cay + paz * caz) / (pNorm * cNorm)))
            const angleDeg = (Math.acos(dot) * 180) / Math.PI
            if (angleDeg >= 5 && angleDeg <= 130) {
              for (const g of targets) {
                pushSample(g.bifurcation_angle_degrees, angleDeg)
              }
            }
          }
          if (pRad > 0.005 && radii[cIdx] > 0.002 && radii[cIdx] <= pRad) {
            for (const g of targets) {
              pushSample(g.child_to_parent_radius_ratio, radii[cIdx] / pRad)
            }
          }
        }
      }

      // True multi-child furcations: Murray / Da Vinci exponent & cross-section area conservation
      if (children.length >= 2 && pRad > 0.015) {
        const cRadii = children.map((c) => radii[c]).filter((r) => r > 0.004)
        if (cRadii.length >= 2) {
          const areaRatio = cRadii.reduce((acc, r) => acc + r * r, 0) / (pRad * pRad)
          if (areaRatio > 0.2 && areaRatio < 2.2) {
            for (const g of targets) {
              pushSample(g.area_preservation_ratio, areaRatio)
            }
          }
          const alpha = solveMurrayExponent(pRad, cRadii)
          if (Number.isFinite(alpha)) {
            for (const g of targets) {
              pushSample(g.murray_taper_exponent, alpha)
            }
          }
        }
      }
    }
  }

  const formatGroup = (g) => ({
    tree_count: g.tree_count,
    cylinder_count: g.cylinder_count,
    bifurcation_angle_degrees: finalizeAccumulator(g.bifurcation_angle_degrees, 3),
    murray_taper_exponent: finalizeAccumulator(g.murray_taper_exponent, 4),
    area_preservation_ratio: finalizeAccumulator(g.area_preservation_ratio, 4),
    child_to_parent_radius_ratio: finalizeAccumulator(g.child_to_parent_radius_ratio, 4),
    max_branch_order: finalizeAccumulator(g.max_branch_order, 2),
    order_1_to_0_radius_ratio: finalizeAccumulator(g.order_radius_decay_ratio, 4),
  })

  return {
    source_archive: zipPath,
    all_trees: formatGroup(allStats),
    conifer_trees_psyl_lxdc: formatGroup(coniferStats),
    broadleaf_trees_fexc_fsyl: formatGroup(broadleafStats),
  }
}

async function main() {
  const angers = analyzeAngers()
  const cabo = await analyzeCabo()
  const bark = analyzeBarkAllometry()
  const wythamAndWakehurst = analyzeWythamAndWakehurst()
  const qsmCylinders = analyzeOptimalQsms()

  const summary = {
    generated_at: new Date().toISOString(),
    datasets_root: DATASETS_ROOT,
    key_wavelengths_nm: KEY_WAVELENGTHS,
    angers_2003: angers,
    cabo_2018_2019: cabo,
    bark_allometry: bark,
    wytham_and_wakehurst_tls: wythamAndWakehurst,
    treeqsm_millimeter_cylinders: qsmCylinders,
  }

  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`)
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack || error.message : String(error)}\n`)
  process.exit(1)
})
