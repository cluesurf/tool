#!/usr/bin/env node
// Automated Real-Photo Botanical Visual Comparison & Photorealism Audit
// Fetches research-grade iNaturalist reference photos for any plant species,
// computes objective HSV/acropetal/foliage/silhouette botanical visual-gap metrics
// against rendered stills, and emits a side-by-side HTML contact sheet + JSON report.

import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'

const DEFAULT_RENDER_PATH =
  '/Users/lancepollard/base/crew/cluesurf/deck/term/deck/tool/tmp/shasta-unified/day-stills/03-lupine-sage-buckwheat-macro.png'
const DEFAULT_REFERENCE_ROOT = '/Volumes/Data/datasets/botany-research/reference-photos'
const DEFAULT_AUDIT_ROOT =
  '/Users/lancepollard/base/crew/cluesurf/deck/term/deck/tool/tmp/species-audit'
const USER_AGENT =
  'ClueSurfBotanicalAudit/1.0 (+https://clue.surf; botanical-reference-verification)'

function parseArguments(argv) {
  const options = {
    species: 'Lupinus albifrons',
    render: '',
    baselineRender: '',
    maximumPhotos: 6,
    forceRefresh: false,
    referenceRoot: DEFAULT_REFERENCE_ROOT,
    outputDirectory: '',
    label: 'Current Render',
    baselineLabel: 'Baseline Render',
  }

  for (let index = 0; index < argv.length; index++) {
    const token = argv[index]
    if (token === '--species' && argv[index + 1]) {
      options.species = argv[++index]
    } else if (token === '--render' && argv[index + 1]) {
      options.render = argv[++index]
    } else if (token === '--baseline-render' && argv[index + 1]) {
      options.baselineRender = argv[++index]
    } else if (token === '--maximum-photos' && argv[index + 1]) {
      options.maximumPhotos = Math.max(4, Math.min(8, Number.parseInt(argv[++index], 10) || 6))
    } else if (token === '--force-refresh') {
      options.forceRefresh = true
    } else if (token === '--reference-directory' && argv[index + 1]) {
      options.referenceRoot = argv[++index]
    } else if (token === '--output-directory' && argv[index + 1]) {
      options.outputDirectory = argv[++index]
    } else if (token === '--label' && argv[index + 1]) {
      options.label = argv[++index]
    } else if (token === '--baseline-label' && argv[index + 1]) {
      options.baselineLabel = argv[++index]
    }
  }

  if (!options.render && fs.existsSync(DEFAULT_RENDER_PATH)) {
    options.render = DEFAULT_RENDER_PATH
  }
  return options
}

function slugifySpecies(speciesName) {
  return speciesName
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
}

function roundNumber(value, digits = 3) {
  if (!Number.isFinite(value)) return 0
  const factor = Math.pow(10, digits)
  return Math.round(value * factor) / factor
}

function percentile(sortedValues, fraction) {
  if (!sortedValues.length) return 0
  const position = Math.max(0, Math.min(sortedValues.length - 1, fraction * (sortedValues.length - 1)))
  const lowerIndex = Math.floor(position)
  const upperIndex = Math.min(sortedValues.length - 1, lowerIndex + 1)
  const weight = position - lowerIndex
  return sortedValues[lowerIndex] * (1 - weight) + sortedValues[upperIndex] * weight
}

function median(values) {
  const finite = values.filter(Number.isFinite).sort((a, b) => a - b)
  return percentile(finite, 0.5)
}

function mean(values) {
  const finite = values.filter(Number.isFinite)
  if (!finite.length) return 0
  let total = 0
  for (const value of finite) total += value
  return total / finite.length
}

function circularHueStats(huesDegrees) {
  if (!huesDegrees.length) {
    return {
      meanDegrees: 0,
      stdDegrees: 0,
      p10Degrees: 0,
      p50Degrees: 0,
      p90Degrees: 0,
      spreadP90MinusP10: 0,
    }
  }
  let sinSum = 0
  let cosSum = 0
  for (const deg of huesDegrees) {
    const rad = (deg * Math.PI) / 180
    sinSum += Math.sin(rad)
    cosSum += Math.cos(rad)
  }
  const meanRad = Math.atan2(sinSum / huesDegrees.length, cosSum / huesDegrees.length)
  const meanDegrees = ((meanRad * 180) / Math.PI + 360) % 360
  const resultant = Math.hypot(sinSum, cosSum) / huesDegrees.length
  const stdDegrees =
    resultant >= 0.999999
      ? 0
      : (Math.sqrt(Math.max(0, -2 * Math.log(Math.max(1e-6, resultant)))) * 180) / Math.PI

  // Unwrap around circular mean so percentiles handle red/magenta wraparound cleanly
  const unwrapped = huesDegrees
    .map((deg) => {
      let delta = deg - meanDegrees
      while (delta > 180) delta -= 360
      while (delta < -180) delta += 360
      return meanDegrees + delta
    })
    .sort((a, b) => a - b)

  const p10Raw = percentile(unwrapped, 0.1)
  const p50Raw = percentile(unwrapped, 0.5)
  const p90Raw = percentile(unwrapped, 0.9)

  return {
    meanDegrees: roundNumber(meanDegrees, 2),
    stdDegrees: roundNumber(stdDegrees, 2),
    p10Degrees: roundNumber(((p10Raw % 360) + 360) % 360, 2),
    p50Degrees: roundNumber(((p50Raw % 360) + 360) % 360, 2),
    p90Degrees: roundNumber(((p90Raw % 360) + 360) % 360, 2),
    spreadP90MinusP10: roundNumber(p90Raw - p10Raw, 2),
  }
}

function circularHueDistance(hueA, hueB) {
  let delta = Math.abs(hueA - hueB) % 360
  if (delta > 180) delta = 360 - delta
  return delta
}

function rgbToHsv(redByte, greenByte, blueByte) {
  const r = redByte / 255
  const g = greenByte / 255
  const b = blueByte / 255
  const maximum = Math.max(r, g, b)
  const minimum = Math.min(r, g, b)
  const delta = maximum - minimum
  let hue = 0
  if (delta > 1e-6) {
    if (maximum === r) {
      hue = 60 * (((g - b) / delta) % 6)
    } else if (maximum === g) {
      hue = 60 * ((b - r) / delta + 2)
    } else {
      hue = 60 * ((r - g) / delta + 4)
    }
    if (hue < 0) hue += 360
  }
  const saturation = maximum > 1e-6 ? delta / maximum : 0
  return { hue, saturation, value: maximum }
}

function hsvToCssHex(hueDegrees, saturation, value) {
  const c = value * saturation
  const x = c * (1 - Math.abs(((hueDegrees / 60) % 2) - 1))
  const m = value - c
  let r = 0
  let g = 0
  let b = 0
  if (hueDegrees < 60) {
    r = c; g = x; b = 0
  } else if (hueDegrees < 120) {
    r = x; g = c; b = 0
  } else if (hueDegrees < 180) {
    r = 0; g = c; b = x
  } else if (hueDegrees < 240) {
    r = 0; g = x; b = c
  } else if (hueDegrees < 300) {
    r = x; g = 0; b = c
  } else {
    r = c; g = 0; b = x
  }
  const toHex = (channel) =>
    Math.max(0, Math.min(255, Math.round((channel + m) * 255)))
      .toString(16)
      .padStart(2, '0')
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`
}

function probeImageDimensions(imagePath) {
  const output = execFileSync(
    'ffprobe',
    [
      '-v', 'error',
      '-select_streams', 'v:0',
      '-show_entries', 'stream=width,height',
      '-of', 'json',
      imagePath,
    ],
    { encoding: 'utf8' }
  )
  const parsed = JSON.parse(output)
  const stream = parsed.streams?.[0]
  if (!stream || !stream.width || !stream.height) {
    throw new Error(`Could not probe image dimensions for ${imagePath}`)
  }
  return { width: Number(stream.width), height: Number(stream.height) }
}

function decodeImageRgb24(imagePath, targetWidth = 480) {
  const original = probeImageDimensions(imagePath)
  const scaleWidth = Math.min(targetWidth, original.width)
  const scaleHeight = Math.max(2, Math.round((original.height * scaleWidth) / original.width / 2) * 2)
  const rgbBuffer = execFileSync(
    'ffmpeg',
    [
      '-v', 'error',
      '-i', imagePath,
      '-vf', `scale=${scaleWidth}:${scaleHeight}`,
      '-frames:v', '1',
      '-f', 'rawvideo',
      '-pix_fmt', 'rgb24',
      '-',
    ],
    { maxBuffer: 64 * 1024 * 1024 }
  )
  const expectedLength = scaleWidth * scaleHeight * 3
  if (rgbBuffer.length < expectedLength) {
    throw new Error(`Decoded RGB buffer truncated for ${imagePath}: got ${rgbBuffer.length}, expected ${expectedLength}`)
  }
  return {
    originalWidth: original.width,
    originalHeight: original.height,
    width: scaleWidth,
    height: scaleHeight,
    rgb: rgbBuffer,
  }
}

async function fetchInaturalistReferencePhotos(speciesName, referenceDirectory, maximumPhotos, forceRefresh) {
  fs.mkdirSync(referenceDirectory, { recursive: true })
  const metadataPath = path.join(referenceDirectory, 'metadata.json')

  if (!forceRefresh && fs.existsSync(metadataPath)) {
    try {
      const cached = JSON.parse(fs.readFileSync(metadataPath, 'utf8'))
      const existingPhotos = (cached.photos || []).filter((entry) =>
        fs.existsSync(path.join(referenceDirectory, entry.filename))
      )
      if (existingPhotos.length >= Math.min(4, maximumPhotos)) {
        return { metadataPath, metadata: cached, fromCache: true }
      }
    } catch {
      // Fall through to refresh cache cleanly
    }
  }

  const queryParams = new URLSearchParams({
    taxon_name: speciesName,
    quality_grade: 'research',
    photos: 'true',
    per_page: '20',
    order_by: 'votes',
  })
  const apiUrl = `https://api.inaturalist.org/v1/observations?${queryParams.toString()}`
  const response = await fetch(apiUrl, {
    headers: {
      'User-Agent': USER_AGENT,
      Accept: 'application/json',
    },
  })
  if (!response.ok) {
    throw new Error(`iNaturalist API returned HTTP ${response.status} for ${apiUrl}`)
  }
  const payload = await response.json()
  const observations = Array.isArray(payload.results) ? payload.results : []
  if (!observations.length) {
    throw new Error(`No research-grade iNaturalist observations found for "${speciesName}"`)
  }

  const selectedPhotos = []
  const seenObservationIds = new Set()
  let taxonId = null
  let commonName = ''

  for (const observation of observations) {
    if (selectedPhotos.length >= maximumPhotos) break
    if (seenObservationIds.has(observation.id)) continue
    const photos = Array.isArray(observation.photos) ? observation.photos : []
    if (!photos.length) continue

    // Prefer landscape or near-square full-plant / close-up bloom photos with good resolution
    const chosenPhoto = photos.find((photo) => {
      const dims = photo.original_dimensions
      if (!dims) return true
      return dims.width >= 600 && dims.height >= 450
    }) || photos[0]

    const rawUrl = chosenPhoto.url || ''
    if (!rawUrl) continue
    const largeUrl = rawUrl.replace('/square.', '/large.').replace('/small.', '/large.').replace('/medium.', '/large.')
    const fallbackUrl = rawUrl.replace('/square.', '/medium.')

    let imageBytes = null
    let finalUrl = largeUrl
    for (const candidateUrl of [largeUrl, fallbackUrl]) {
      try {
        const photoResponse = await fetch(candidateUrl, {
          headers: { 'User-Agent': USER_AGENT },
        })
        if (photoResponse.ok) {
          const arrayBuffer = await photoResponse.arrayBuffer()
          if (arrayBuffer.byteLength > 8000) {
            imageBytes = Buffer.from(arrayBuffer)
            finalUrl = candidateUrl
            break
          }
        }
      } catch {
        // Try fallback size
      }
    }
    if (!imageBytes) continue

    seenObservationIds.add(observation.id)
    if (!taxonId && observation.taxon) {
      taxonId = observation.taxon.id || null
      commonName = observation.taxon.preferred_common_name || ''
    }

    const indexNumber = String(selectedPhotos.length + 1).padStart(2, '0')
    const extension = finalUrl.toLowerCase().includes('.png') ? 'png' : 'jpg'
    const filename = `photo-${indexNumber}.${extension}`
    const localPath = path.join(referenceDirectory, filename)
    fs.writeFileSync(localPath, imageBytes)

    selectedPhotos.push({
      filename,
      localPath,
      observationId: observation.id,
      observationUrl: `https://www.inaturalist.org/observations/${observation.id}`,
      photoId: chosenPhoto.id,
      photoUrl: finalUrl,
      photographer:
        observation.user?.name ||
        observation.user?.login ||
        chosenPhoto.attribution ||
        'Unknown iNaturalist contributor',
      attribution: chosenPhoto.attribution || '',
      licenseCode: chosenPhoto.license_code || observation.license_code || 'all-rights-reserved',
      observedOn: observation.observed_on || '',
      placeGuess: observation.place_guess || '',
      originalDimensions: chosenPhoto.original_dimensions || null,
    })
  }

  if (selectedPhotos.length < 1) {
    throw new Error(`Failed to download any valid iNaturalist reference photos for "${speciesName}"`)
  }

  const metadata = {
    species: speciesName,
    slug: slugifySpecies(speciesName),
    taxonId,
    commonName,
    fetchedAt: new Date().toISOString(),
    apiUrl,
    photoCount: selectedPhotos.length,
    photos: selectedPhotos,
  }
  fs.writeFileSync(metadataPath, JSON.stringify(metadata, null, 2))
  return { metadataPath, metadata, fromCache: false }
}

function detectHudChromeMask(decoded, excludeHudChrome) {
  const { width, height, rgb } = decoded
  const excluded = new Uint8Array(width * height)
  if (!excludeHudChrome) return excluded

  // Check if top-left bar has dark uniform semi-opaque HUD overlay (like ClueSurf Engine banner)
  let darkTopPixels = 0
  let sampledTopPixels = 0
  const topBandMaxY = Math.floor(height * 0.16)
  for (let y = 4; y < topBandMaxY; y += 2) {
    for (let x = 8; x < Math.floor(width * 0.65); x += 2) {
      const offset = (y * width + x) * 3
      const r = rgb[offset]
      const g = rgb[offset + 1]
      const b = rgb[offset + 2]
      sampledTopPixels++
      if (r < 42 && g < 48 && b < 58 && Math.abs(r - b) < 22) darkTopPixels++
    }
  }
  const hasTopHud = sampledTopPixels > 0 && darkTopPixels / sampledTopPixels > 0.45

  let darkBottomPixels = 0
  let sampledBottomPixels = 0
  const bottomBandMinY = Math.floor(height * 0.89)
  for (let y = bottomBandMinY; y < height - 2; y += 2) {
    for (let x = 8; x < Math.floor(width * 0.58); x += 2) {
      const offset = (y * width + x) * 3
      const r = rgb[offset]
      const g = rgb[offset + 1]
      const b = rgb[offset + 2]
      sampledBottomPixels++
      if (r < 42 && g < 48 && b < 58 && Math.abs(r - b) < 22) darkBottomPixels++
    }
  }
  const hasBottomHud = sampledBottomPixels > 0 && darkBottomPixels / sampledBottomPixels > 0.35

  if (hasTopHud) {
    for (let y = 0; y < topBandMaxY; y++) {
      for (let x = 0; x < width; x++) excluded[y * width + x] = 1
    }
  }
  if (hasBottomHud) {
    for (let y = bottomBandMinY; y < height; y++) {
      for (let x = 0; x < Math.floor(width * 0.62); x++) excluded[y * width + x] = 1
    }
  }
  return excluded
}

function analyzeBotanicalImage(imagePath, options = {}) {
  const excludeHudChrome = Boolean(options.excludeHudChrome)
  const decoded = decodeImageRgb24(imagePath, 480)
  const { width, height, rgb } = decoded
  const totalPixels = width * height
  const excludedMask = detectHudChromeMask(decoded, excludeHudChrome)

  const hsvH = new Float32Array(totalPixels)
  const hsvS = new Float32Array(totalPixels)
  const hsvV = new Float32Array(totalPixels)
  const blossomMask = new Uint8Array(totalPixels)
  const foliageMask = new Uint8Array(totalPixels)

  const blossomHues = []
  const blossomSats = []
  const blossomVals = []
  let magentaVioletCount = 0
  let blueVioletCount = 0
  let paleLavenderCount = 0

  const foliageHues = []
  const foliageSats = []
  const foliageVals = []
  let silverySageCount = 0
  let darkEmeraldCount = 0

  let floralMinX = width
  let floralMaxX = 0
  let floralMinY = height
  let floralMaxY = 0
  let canopyMinX = width
  let canopyMaxX = 0
  let canopyMinY = height
  let canopyMaxY = 0
  let analyzedPixelCount = 0

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pixelIndex = y * width + x
      if (excludedMask[pixelIndex]) continue
      analyzedPixelCount++

      const offset = pixelIndex * 3
      const { hue, saturation, value } = rgbToHsv(rgb[offset], rgb[offset + 1], rgb[offset + 2])
      hsvH[pixelIndex] = hue
      hsvS[pixelIndex] = saturation
      hsvV[pixelIndex] = value

      // Violet / indigo / magenta-purple / lavender floral range (covers Lupinus & alpine purple flora)
      const isPurpleFloral =
        hue >= 210 &&
        hue <= 338 &&
        saturation >= 0.14 &&
        value >= 0.15 &&
        // Reject sky blue: very bright cyan-blue in top strip with low red
        !(hue < 224 && value > 0.72 && y < height * 0.25)

      if (isPurpleFloral) {
        blossomMask[pixelIndex] = 1
        blossomHues.push(hue)
        blossomSats.push(saturation)
        blossomVals.push(value)
        if (hue >= 256 && hue <= 338) magentaVioletCount++
        else if (hue >= 210 && hue < 256) blueVioletCount++
        if (saturation <= 0.36 && value >= 0.52) paleLavenderCount++

        if (x < floralMinX) floralMinX = x
        if (x > floralMaxX) floralMaxX = x
        if (y < floralMinY) floralMinY = y
        if (y > floralMaxY) floralMaxY = y
        if (x < canopyMinX) canopyMinX = x
        if (x > canopyMaxX) canopyMaxX = x
        if (y < canopyMinY) canopyMinY = y
        if (y > canopyMaxY) canopyMaxY = y
      }

      // Foliage mask: both green leaves AND desaturated silvery-sage pubescent Lupinus albifrons leaves
      const isGreenFoliage = hue >= 62 && hue <= 186 && saturation >= 0.08 && saturation <= 0.88 && value >= 0.12 && value <= 0.88
      const isSilverySageLeaf =
        hue >= 75 && hue <= 205 && saturation >= 0.04 && saturation <= 0.34 && value >= 0.30 && value <= 0.78

      if (isGreenFoliage || isSilverySageLeaf) {
        foliageMask[pixelIndex] = 1
        foliageHues.push(hue)
        foliageSats.push(saturation)
        foliageVals.push(value)
        if (saturation <= 0.34 && value >= 0.28) silverySageCount++
        if (saturation >= 0.40 && value <= 0.38) darkEmeraldCount++

        if (x < canopyMinX) canopyMinX = x
        if (x > canopyMaxX) canopyMaxX = x
        if (y < canopyMinY) canopyMinY = y
        if (y > canopyMaxY) canopyMaxY = y
      }
    }
  }

  // Banner-eye white/ivory spot detection: bright, low-saturation pixels tightly embedded inside/beside blossom pixels
  let floralNeighborhoodWhiteEyeCount = 0
  let floralNeighborhoodTotalCount = 0
  const eyeRadius = 3
  for (let y = eyeRadius; y < height - eyeRadius; y++) {
    for (let x = eyeRadius; x < width - eyeRadius; x++) {
      const pixelIndex = y * width + x
      if (excludedMask[pixelIndex]) continue
      if (blossomMask[pixelIndex]) {
        floralNeighborhoodTotalCount++
        continue
      }
      const sat = hsvS[pixelIndex]
      const val = hsvV[pixelIndex]
      const hue = hsvH[pixelIndex]
      // Crisp white, ivory, cream, or very pale pink-cream banner eye spot
      const isIvoryOrWhite =
        val >= 0.56 &&
        (sat <= 0.24 || (sat <= 0.32 && (hue <= 68 || hue >= 250)))
      if (!isIvoryOrWhite) continue

      let floralNeighbors = 0
      for (let dy = -eyeRadius; dy <= eyeRadius; dy++) {
        const rowBase = (y + dy) * width
        for (let dx = -eyeRadius; dx <= eyeRadius; dx++) {
          if (blossomMask[rowBase + x + dx]) floralNeighbors++
        }
      }
      // Require strong floral enclosure so background clouds/rocks do not masquerade as banner eyes
      if (floralNeighbors >= 12) {
        floralNeighborhoodWhiteEyeCount++
        floralNeighborhoodTotalCount++
      }
    }
  }

  // Vertical acropetal gradient along flower spikes (top 20% apical buds vs upper-mid 35% vs lower 45%)
  const apicalHues = []
  const apicalSats = []
  const apicalVals = []
  let apicalSilveryBudPixels = 0
  let apicalSampledPixels = 0

  const upperMidHues = []
  const upperMidSats = []
  const upperMidVals = []
  let upperMidMagentaCount = 0

  const lowerHues = []
  const lowerSats = []
  const lowerVals = []
  let lowerBlueVioletCount = 0

  const columnTopY = new Int32Array(width).fill(-1)
  const floralSpanY = Math.max(1, floralMaxY - floralMinY)
  if (blossomHues.length >= 25 && floralMaxY > floralMinY) {
    for (let y = floralMinY; y <= floralMaxY; y++) {
      const verticalFractionFromTop = (y - floralMinY) / floralSpanY
      for (let x = floralMinX; x <= floralMaxX; x++) {
        const pixelIndex = y * width + x
        if (excludedMask[pixelIndex]) continue
        if (blossomMask[pixelIndex] && columnTopY[x] === -1) {
          columnTopY[x] = y
        }
        const isBlossom = blossomMask[pixelIndex] === 1
        const sat = hsvS[pixelIndex]
        const val = hsvV[pixelIndex]
        const hue = hsvH[pixelIndex]

        if (verticalFractionFromTop < 0.22) {
          // Include both pale lavender blossoms AND fuzzy silvery-sage buds right in the apical crown
          const isBudLike =
            isBlossom ||
            (sat <= 0.34 && val >= 0.32 && val <= 0.85 && (hue >= 70 && hue <= 325))
          if (isBudLike && (isBlossom || foliageMask[pixelIndex])) {
            apicalSampledPixels++
            if (sat <= 0.36 && val >= 0.32) apicalSilveryBudPixels++
          }
          if (isBlossom) {
            apicalHues.push(hue)
            apicalSats.push(sat)
            apicalVals.push(val)
          }
        } else if (verticalFractionFromTop < 0.57) {
          if (isBlossom) {
            upperMidHues.push(hue)
            upperMidSats.push(sat)
            upperMidVals.push(val)
            if (hue >= 256 && hue <= 338) upperMidMagentaCount++
          }
        } else {
          if (isBlossom) {
            lowerHues.push(hue)
            lowerSats.push(sat)
            lowerVals.push(val)
            if (hue >= 210 && hue < 256) lowerBlueVioletCount++
          }
        }
      }
    }
  }

  // Silhouette & radial mounding spread metrics
  const floralWidth = floralMaxX >= floralMinX ? floralMaxX - floralMinX + 1 : 0
  const floralHeight = floralMaxY >= floralMinY ? floralMaxY - floralMinY + 1 : 0
  const canopyWidth = canopyMaxX >= canopyMinX ? canopyMaxX - canopyMinX + 1 : 0
  const canopyHeight = canopyMaxY >= canopyMinY ? canopyMaxY - canopyMinY + 1 : 0

  // Compute radial mounding curvature: compare center-column floral top height vs outer-third floral top height
  const activeColumns = []
  for (let x = floralMinX; x <= floralMaxX; x++) {
    if (columnTopY[x] >= 0) activeColumns.push({ x, topY: columnTopY[x] })
  }
  let domeCurvatureIndex = 0
  if (activeColumns.length >= 12) {
    const third = Math.floor(activeColumns.length / 3)
    const leftTop = mean(activeColumns.slice(0, third).map((c) => c.topY))
    const centerTop = mean(activeColumns.slice(third, activeColumns.length - third).map((c) => c.topY))
    const rightTop = mean(activeColumns.slice(activeColumns.length - third).map((c) => c.topY))
    const outerAverageTop = (leftTop + rightTop) * 0.5
    // Positive when center rises higher (smaller Y) than outer shoulders like a natural mounding dome
    domeCurvatureIndex = (outerAverageTop - centerTop) / Math.max(1, floralHeight)
  }

  const blossomHueStats = circularHueStats(blossomHues)
  const blossomSatSorted = [...blossomSats].sort((a, b) => a - b)
  const blossomValSorted = [...blossomVals].sort((a, b) => a - b)
  const foliageSatSorted = [...foliageSats].sort((a, b) => a - b)
  const foliageValSorted = [...foliageVals].sort((a, b) => a - b)

  const apicalHueStats = circularHueStats(apicalHues)
  const upperMidHueStats = circularHueStats(upperMidHues)
  const lowerHueStats = circularHueStats(lowerHues)

  const blossomCount = blossomHues.length
  const foliageCount = foliageHues.length
  const apicalSatMean = mean(apicalSats)
  const upperMidSatMean = mean(upperMidSats)
  const lowerSatMean = mean(lowerSats)
  const apicalValMean = mean(apicalVals)
  const lowerValMean = mean(lowerVals)

  return {
    imagePath,
    originalDimensions: { width: decoded.originalWidth, height: decoded.originalHeight },
    analyzedDimensions: { width, height },
    analyzedPixelCount,
    blossom: {
      pixelCount: blossomCount,
      coverageFraction: roundNumber(blossomCount / Math.max(1, analyzedPixelCount), 4),
      hue: blossomHueStats,
      magentaVioletFraction: roundNumber(magentaVioletCount / Math.max(1, blossomCount), 4),
      blueVioletFraction: roundNumber(blueVioletCount / Math.max(1, blossomCount), 4),
      paleLavenderFraction: roundNumber(paleLavenderCount / Math.max(1, blossomCount), 4),
      saturationMean: roundNumber(mean(blossomSats), 4),
      saturationP10: roundNumber(percentile(blossomSatSorted, 0.1), 4),
      saturationP90: roundNumber(percentile(blossomSatSorted, 0.9), 4),
      valueMean: roundNumber(mean(blossomVals), 4),
      valueP10: roundNumber(percentile(blossomValSorted, 0.1), 4),
      valueP90: roundNumber(percentile(blossomValSorted, 0.9), 4),
      whiteBannerEyeRatio: roundNumber(
        floralNeighborhoodWhiteEyeCount / Math.max(1, floralNeighborhoodTotalCount),
        4
      ),
      representativeSwatchHex: hsvToCssHex(
        blossomHueStats.meanDegrees,
        mean(blossomSats),
        mean(blossomVals)
      ),
    },
    foliage: {
      pixelCount: foliageCount,
      coverageFraction: roundNumber(foliageCount / Math.max(1, analyzedPixelCount), 4),
      hueMeanDegrees: circularHueStats(foliageHues).meanDegrees,
      saturationMean: roundNumber(mean(foliageSats), 4),
      saturationP25: roundNumber(percentile(foliageSatSorted, 0.25), 4),
      saturationP75: roundNumber(percentile(foliageSatSorted, 0.75), 4),
      valueMean: roundNumber(mean(foliageVals), 4),
      valueP25: roundNumber(percentile(foliageValSorted, 0.25), 4),
      valueP75: roundNumber(percentile(foliageValSorted, 0.75), 4),
      silverySageFraction: roundNumber(silverySageCount / Math.max(1, foliageCount), 4),
      darkEmeraldFraction: roundNumber(darkEmeraldCount / Math.max(1, foliageCount), 4),
      representativeSwatchHex: hsvToCssHex(
        circularHueStats(foliageHues).meanDegrees,
        mean(foliageSats),
        mean(foliageVals)
      ),
    },
    acropetalGradient: {
      apicalBand: {
        pixelCount: apicalHues.length,
        hueMeanDegrees: apicalHueStats.meanDegrees,
        saturationMean: roundNumber(apicalSatMean, 4),
        valueMean: roundNumber(apicalValMean, 4),
        silveryBudFraction: roundNumber(apicalSilveryBudPixels / Math.max(1, apicalSampledPixels), 4),
      },
      upperMidBand: {
        pixelCount: upperMidHues.length,
        hueMeanDegrees: upperMidHueStats.meanDegrees,
        saturationMean: roundNumber(upperMidSatMean, 4),
        valueMean: roundNumber(mean(upperMidVals), 4),
        magentaVioletFraction: roundNumber(upperMidMagentaCount / Math.max(1, upperMidHues.length), 4),
      },
      lowerBand: {
        pixelCount: lowerHues.length,
        hueMeanDegrees: lowerHueStats.meanDegrees,
        saturationMean: roundNumber(lowerSatMean, 4),
        valueMean: roundNumber(lowerValMean, 4),
        blueVioletFraction: roundNumber(lowerBlueVioletCount / Math.max(1, lowerHues.length), 4),
      },
      midToLowerHueShiftDegrees: roundNumber(
        circularHueDistance(upperMidHueStats.meanDegrees, lowerHueStats.meanDegrees),
        2
      ),
      apicalDesaturationDrop: roundNumber(lowerSatMean - apicalSatMean, 4),
      apicalValueLift: roundNumber(apicalValMean - lowerValMean, 4),
    },
    silhouette: {
      floralWidthToHeightRatio: roundNumber(floralWidth / Math.max(1, floralHeight), 3),
      canopyWidthToHeightRatio: roundNumber(canopyWidth / Math.max(1, canopyHeight), 3),
      domeCurvatureIndex: roundNumber(domeCurvatureIndex, 3),
      floralBoundingBox: {
        minX: floralMinX,
        maxX: floralMaxX,
        minY: floralMinY,
        maxY: floralMaxY,
      },
    },
  }
}

function aggregateReferenceMetrics(photoAnalyses) {
  const validBlossom = photoAnalyses.filter((entry) => entry.blossom.pixelCount >= 100)
  const validFoliage = photoAnalyses.filter((entry) => entry.foliage.pixelCount >= 100)
  const blossomPool = validBlossom.length ? validBlossom : photoAnalyses
  const foliagePool = validFoliage.length ? validFoliage : photoAnalyses

  const refBlossomHue = circularHueStats(blossomPool.map((p) => p.blossom.hue.meanDegrees)).meanDegrees
  const refFoliageHue = circularHueStats(foliagePool.map((p) => p.foliage.hueMeanDegrees)).meanDegrees
  const refBlossomSat = median(blossomPool.map((p) => p.blossom.saturationMean))
  const refBlossomVal = median(blossomPool.map((p) => p.blossom.valueMean))
  const refFoliageSat = median(foliagePool.map((p) => p.foliage.saturationMean))
  const refFoliageVal = median(foliagePool.map((p) => p.foliage.valueMean))

  return {
    photoCount: photoAnalyses.length,
    blossom: {
      hueMeanMedianDegrees: roundNumber(refBlossomHue, 2),
      hueSpreadMedianDegrees: roundNumber(median(blossomPool.map((p) => p.blossom.hue.spreadP90MinusP10)), 2),
      magentaVioletMedianFraction: roundNumber(median(blossomPool.map((p) => p.blossom.magentaVioletFraction)), 4),
      blueVioletMedianFraction: roundNumber(median(blossomPool.map((p) => p.blossom.blueVioletFraction)), 4),
      saturationMedian: roundNumber(refBlossomSat, 4),
      valueMedian: roundNumber(refBlossomVal, 4),
      whiteBannerEyeMedianRatio: roundNumber(median(blossomPool.map((p) => p.blossom.whiteBannerEyeRatio)), 4),
      representativeSwatchHex: hsvToCssHex(refBlossomHue, refBlossomSat, refBlossomVal),
    },
    foliage: {
      hueMeanMedianDegrees: roundNumber(refFoliageHue, 2),
      saturationMedian: roundNumber(refFoliageSat, 4),
      valueMedian: roundNumber(refFoliageVal, 4),
      silverySageMedianFraction: roundNumber(median(foliagePool.map((p) => p.foliage.silverySageFraction)), 4),
      darkEmeraldMedianFraction: roundNumber(median(foliagePool.map((p) => p.foliage.darkEmeraldFraction)), 4),
      representativeSwatchHex: hsvToCssHex(refFoliageHue, refFoliageSat, refFoliageVal),
    },
    acropetalGradient: {
      apicalSilveryBudMedianFraction: roundNumber(
        median(blossomPool.map((p) => p.acropetalGradient.apicalBand.silveryBudFraction)),
        4
      ),
      midToLowerHueShiftMedianDegrees: roundNumber(
        median(blossomPool.map((p) => p.acropetalGradient.midToLowerHueShiftDegrees)),
        2
      ),
      apicalDesaturationDropMedian: roundNumber(
        median(blossomPool.map((p) => p.acropetalGradient.apicalDesaturationDrop)),
        4
      ),
      upperMidMagentaMedianFraction: roundNumber(
        median(blossomPool.map((p) => p.acropetalGradient.upperMidBand.magentaVioletFraction)),
        4
      ),
    },
    silhouette: {
      floralWidthToHeightMedian: roundNumber(median(blossomPool.map((p) => p.silhouette.floralWidthToHeightRatio)), 3),
      canopyWidthToHeightMedian: roundNumber(median(photoAnalyses.map((p) => p.silhouette.canopyWidthToHeightRatio)), 3),
      domeCurvatureMedian: roundNumber(median(blossomPool.map((p) => p.silhouette.domeCurvatureIndex)), 3),
    },
  }
}

function evaluatePhotorealismGaps(referenceAggregate, renderAnalysis) {
  const checks = []

  // 1. Blossom Hue Alignment & Magenta-Violet Presence
  const hueErrorDegrees = circularHueDistance(
    renderAnalysis.blossom.hue.meanDegrees,
    referenceAggregate.blossom.hueMeanMedianDegrees
  )
  const magentaTarget = Math.max(0.18, referenceAggregate.blossom.magentaVioletMedianFraction * 0.45)
  const hueAligned = hueErrorDegrees <= 18 && renderAnalysis.blossom.magentaVioletFraction >= magentaTarget
  const hueWarn = !hueAligned && hueErrorDegrees <= 28 && renderAnalysis.blossom.magentaVioletFraction >= magentaTarget * 0.5
  checks.push({
    id: 'blossom-hue-and-magenta-shift',
    title: 'Blossom Hue Alignment & Magenta-Violet Range',
    status: hueAligned ? 'PASS' : hueWarn ? 'WARN' : 'FAIL',
    measured: `Hue ${renderAnalysis.blossom.hue.meanDegrees}° | Magenta-Violet ${(renderAnalysis.blossom.magentaVioletFraction * 100).toFixed(1)}% | Blue-Violet ${(renderAnalysis.blossom.blueVioletFraction * 100).toFixed(1)}%`,
    referenceTarget: `Hue ${referenceAggregate.blossom.hueMeanMedianDegrees}° (±18°) | Magenta-Violet ≥ ${(magentaTarget * 100).toFixed(1)}% (ref median ${(referenceAggregate.blossom.magentaVioletMedianFraction * 100).toFixed(1)}%)`,
    gapSummary: hueAligned
      ? 'Blossom hue distribution captures natural violet-to-magenta floral chromaticity.'
      : `Blossoms drift ${hueErrorDegrees.toFixed(1)}° from real photos (synthetic flat blue-purple instead of magenta-violet + indigo-lavender progression).`,
    recommendedFixes: hueAligned
      ? []
      : [
          'Split floral UV atlas into distinct upper-mid magenta-violet/plum-purple opening florets and lower mature blue-violet/indigo florets.',
          'Add subtle warm anthocyanin-pink/orchid tint variation across adjacent blossoms so spikes never read as uniform electric blue.',
        ],
  })

  // 2. Blossom Chromatic Spread (anti-flat single-color plastic petals)
  const spreadTarget = Math.max(16, referenceAggregate.blossom.hueSpreadMedianDegrees * 0.55)
  const spreadPass = renderAnalysis.blossom.hue.spreadP90MinusP10 >= spreadTarget
  const spreadWarn = !spreadPass && renderAnalysis.blossom.hue.spreadP90MinusP10 >= spreadTarget * 0.65
  checks.push({
    id: 'blossom-hue-spread',
    title: 'Blossom Chromatic Spread (P90 - P10 Hue)',
    status: spreadPass ? 'PASS' : spreadWarn ? 'WARN' : 'FAIL',
    measured: `${renderAnalysis.blossom.hue.spreadP90MinusP10}° (P10=${renderAnalysis.blossom.hue.p10Degrees}°, P90=${renderAnalysis.blossom.hue.p90Degrees}°)`,
    referenceTarget: `≥ ${spreadTarget.toFixed(1)}° (ref median ${referenceAggregate.blossom.hueSpreadMedianDegrees}°)`,
    gapSummary: spreadPass
      ? 'Petals exhibit natural multi-hue variation across maturity stages and venation.'
      : 'Petal hue range is too narrow, creating a uniform dyed-plastic look.',
    recommendedFixes: spreadPass
      ? []
      : [
          'Encode multi-zone UV strips (apical bud, opening magenta-violet banner/wings, mature blue-violet banner/wings) plus vertex COLOR_0.',
          'Increase petal base-to-edge chromatic gradient and delicate translucent dark-violet venation contrast.',
        ],
  })

  // 3. Ivory-White Banner Eye Spot Visibility
  const whiteEyeTarget = Math.max(0.025, Math.min(0.18, referenceAggregate.blossom.whiteBannerEyeMedianRatio * 0.4))
  const eyePass = renderAnalysis.blossom.whiteBannerEyeRatio >= whiteEyeTarget
  const eyeWarn = !eyePass && renderAnalysis.blossom.whiteBannerEyeRatio >= whiteEyeTarget * 0.5
  checks.push({
    id: 'banner-eye-spot',
    title: 'Crisp Ivory-White Banner Eye Spot',
    status: eyePass ? 'PASS' : eyeWarn ? 'WARN' : 'FAIL',
    measured: `${(renderAnalysis.blossom.whiteBannerEyeRatio * 100).toFixed(2)}% enclosed floral highlight ratio`,
    referenceTarget: `≥ ${(whiteEyeTarget * 100).toFixed(2)}% (ref median ${(referenceAggregate.blossom.whiteBannerEyeMedianRatio * 100).toFixed(2)}%)`,
    gapSummary: eyePass
      ? 'Reflexed banner petals display crisp high-contrast white/ivory eye spots visible in macro and mid-shot.'
      : 'White/ivory banner eye spots are too faint or narrow to read clearly against the violet hood.',
    recommendedFixes: eyePass
      ? []
      : [
          'Widen and brighten the central ivory-white/cream banner eye patch on upper-mid fresh standard petals (albedo ~0.95, 0.93, 0.90).',
          'Shift lower mature pollinated banner eyes subtly toward magenta-rose/plum-white so pollination state reads naturally.',
        ],
  })

  // 4. Pubescent Silvery-Sage Foliage (anti-dark-glossy-emerald)
  const satCeiling = Math.min(0.46, referenceAggregate.foliage.saturationMedian + 0.1)
  const valFloor = Math.max(0.28, referenceAggregate.foliage.valueMedian - 0.12)
  const silveryTarget = Math.max(0.22, referenceAggregate.foliage.silverySageMedianFraction * 0.45)
  const foliagePass =
    renderAnalysis.foliage.saturationMean <= satCeiling &&
    renderAnalysis.foliage.valueMean >= valFloor &&
    renderAnalysis.foliage.silverySageFraction >= silveryTarget
  const foliageWarn =
    !foliagePass &&
    renderAnalysis.foliage.saturationMean <= satCeiling + 0.08 &&
    renderAnalysis.foliage.silverySageFraction >= silveryTarget * 0.5
  checks.push({
    id: 'foliage-silvery-sage-pubescence',
    title: 'Silvery-Sage Pubescent Foliage Albedo & Value',
    status: foliagePass ? 'PASS' : foliageWarn ? 'WARN' : 'FAIL',
    measured: `Sat ${renderAnalysis.foliage.saturationMean.toFixed(3)} | Val ${renderAnalysis.foliage.valueMean.toFixed(3)} | Silvery-Sage ${(renderAnalysis.foliage.silverySageFraction * 100).toFixed(1)}% | Dark-Emerald ${(renderAnalysis.foliage.darkEmeraldFraction * 100).toFixed(1)}%`,
    referenceTarget: `Sat ≤ ${satCeiling.toFixed(3)} (ref ${referenceAggregate.foliage.saturationMedian.toFixed(3)}) | Val ≥ ${valFloor.toFixed(3)} (ref ${referenceAggregate.foliage.valueMedian.toFixed(3)}) | Silvery-Sage ≥ ${(silveryTarget * 100).toFixed(1)}%`,
    gapSummary: foliagePass
      ? 'Foliage matches desaturated silvery-sage Lupinus albifrons trichome reflectance.'
      : 'Foliage reads too dark/saturated emerald green compared to real silvery-pubescent Lupinus albifrons.',
    recommendedFixes: foliagePass
      ? []
      : [
          'Raise leaflet diffuse value and desaturate to pale silvery-sage with dense bright silky-white trichome sheen along edges and midrib.',
          'Increase foliage ORM roughness to 0.78–0.88 (matte velvety hairs, zero glossy specular) and pack dense 7–9 folded leaflet basal rosettes.',
        ],
  })

  // 5. Vertical Acropetal Raceme Maturity Gradient
  const apicalSilveryTarget = Math.max(0.18, referenceAggregate.acropetalGradient.apicalSilveryBudMedianFraction * 0.45)
  const acropetalPass =
    renderAnalysis.acropetalGradient.apicalBand.silveryBudFraction >= apicalSilveryTarget &&
    (renderAnalysis.acropetalGradient.midToLowerHueShiftDegrees >= 4.0 ||
      renderAnalysis.acropetalGradient.apicalDesaturationDrop >= 0.04)
  const acropetalWarn =
    !acropetalPass &&
    (renderAnalysis.acropetalGradient.apicalBand.silveryBudFraction >= apicalSilveryTarget * 0.5 ||
      renderAnalysis.acropetalGradient.midToLowerHueShiftDegrees >= 2.5)
  checks.push({
    id: 'acropetal-raceme-gradient',
    title: 'Acropetal Bottom-to-Top Raceme Maturity Gradient',
    status: acropetalPass ? 'PASS' : acropetalWarn ? 'WARN' : 'FAIL',
    measured: `Apical Silvery-Bud ${(renderAnalysis.acropetalGradient.apicalBand.silveryBudFraction * 100).toFixed(1)}% | Mid→Lower Hue Shift ${renderAnalysis.acropetalGradient.midToLowerHueShiftDegrees}° | Apical Sat Drop ${renderAnalysis.acropetalGradient.apicalDesaturationDrop.toFixed(3)}`,
    referenceTarget: `Apical Silvery-Bud ≥ ${(apicalSilveryTarget * 100).toFixed(1)}% (ref ${(referenceAggregate.acropetalGradient.apicalSilveryBudMedianFraction * 100).toFixed(1)}%) | Hue Shift ≥ 4.0° or Sat Drop ≥ 0.04`,
    gapSummary: acropetalPass
      ? 'Flower spikes taper cleanly from mature lower blooms through fresh mid blooms into fuzzy pale apical buds.'
      : 'Spikes lack sufficient vertical acropetal transition (apical buds look too saturated/identical to lower blooms).',
    recommendedFixes: acropetalPass
      ? []
      : [
          'Map top 20% of every raceme to tight upright fuzzy silvery-sage/pale-lavender unopened buds.',
          'Differentiate upper-mid 35% (vibrant magenta-violet + white eye) from lower 45% (plump blue-violet/indigo + wider whorl spacing).',
        ],
  })

  // 6. Radial Mounding Habit & Silhouette Spread
  const spreadRatioPass = renderAnalysis.silhouette.canopyWidthToHeightRatio >= 0.72
  const domePass = renderAnalysis.silhouette.domeCurvatureIndex >= -0.02
  const habitPass = spreadRatioPass && domePass
  const habitWarn = !habitPass && renderAnalysis.silhouette.canopyWidthToHeightRatio >= 0.55
  checks.push({
    id: 'radial-mounding-habit',
    title: 'Radial Mounding Habit & Shrub Spread',
    status: habitPass ? 'PASS' : habitWarn ? 'WARN' : 'FAIL',
    measured: `Canopy W/H ${renderAnalysis.silhouette.canopyWidthToHeightRatio} | Floral W/H ${renderAnalysis.silhouette.floralWidthToHeightRatio} | Dome Curvature ${renderAnalysis.silhouette.domeCurvatureIndex}`,
    referenceTarget: `Canopy W/H ≥ 0.72 (ref ${referenceAggregate.silhouette.canopyWidthToHeightMedian}) | Dome Curvature ≥ -0.02 (ref ${referenceAggregate.silhouette.domeCurvatureMedian})`,
    gapSummary: habitPass
      ? 'Clump silhouette shows natural radial mounding breadth.'
      : 'Spikes stand too narrowly vertical like parallel poles instead of a domed radially leaning shrub.',
    recommendedFixes: habitPass
      ? []
      : [
          'Angle outer raceme stems 15°–38° radially outward at the base and curve gracefully upward (phototropic J-arc).',
          'Add dense multi-tiered basal silvery-sage foliage cushions and whorled calyx bracts so stems never appear bare or pole-like.',
        ],
  })

  const failCount = checks.filter((check) => check.status === 'FAIL').length
  const warnCount = checks.filter((check) => check.status === 'WARN').length
  const passCount = checks.filter((check) => check.status === 'PASS').length
  const overallVerdict = failCount === 0 && warnCount === 0 ? 'PASS' : failCount === 0 ? 'PARTIAL' : 'FAIL'

  return { overallVerdict, passCount, warnCount, failCount, checks }
}

function escapeHtml(text) {
  return String(text || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

function toFileUrl(absolutePath) {
  return `file://${encodeURI(absolutePath)}`
}

function generateContactSheetHtml(report) {
  const statusBadge = (status) => {
    const colorMap = {
      PASS: 'background:#dcfce7;color:#166534;border:1px solid #86efac;',
      WARN: 'background:#fef3c7;color:#92400e;border:1px solid #fcd34d;',
      FAIL: 'background:#ffe4e6;color:#9f1239;border:1px solid #fda4af;',
      PARTIAL: 'background:#fef3c7;color:#92400e;border:1px solid #fcd34d;',
    }
    return `<span style="display:inline-block;padding:2px 8px;border-radius:4px;font-weight:600;font-size:12px;${colorMap[status] || ''}">${escapeHtml(status)}</span>`
  }

  const refCards = report.referencePhotos
    .map((photo, index) => {
      const m = photo.metrics
      return `
      <div class="card">
        <img src="${toFileUrl(photo.localPath)}" alt="${escapeHtml(report.species)} reference ${index + 1}" />
        <div class="meta">
          <div class="title">Ref #${index + 1} · <a href="${escapeHtml(photo.observationUrl)}" target="_blank">iNat #${photo.observationId}</a></div>
          <div class="sub">${escapeHtml(photo.photographer)} · License: ${escapeHtml(photo.licenseCode)} · ${escapeHtml(photo.placeGuess || photo.observedOn || '')}</div>
          <div class="swatches">
            <span class="swatch" style="background:${m.blossom.representativeSwatchHex}"></span>
            <span>Bloom ${m.blossom.hue.meanDegrees}° (Mag ${(m.blossom.magentaVioletFraction * 100).toFixed(0)}%, Eye ${(m.blossom.whiteBannerEyeRatio * 100).toFixed(1)}%)</span>
          </div>
          <div class="swatches">
            <span class="swatch" style="background:${m.foliage.representativeSwatchHex}"></span>
            <span>Leaf S=${m.foliage.saturationMean.toFixed(2)} V=${m.foliage.valueMean.toFixed(2)} (Silver ${(m.foliage.silverySageFraction * 100).toFixed(0)}%)</span>
          </div>
        </div>
      </div>`
    })
    .join('\n')

  const renderCards = []
  if (report.baselineRender) {
    const bm = report.baselineRender.metrics
    renderCards.push(`
      <div class="card render-card">
        <img src="${toFileUrl(report.baselineRender.imagePath)}" alt="${escapeHtml(report.baselineRender.label)}" />
        <div class="meta">
          <div class="title">${escapeHtml(report.baselineRender.label)} · ${statusBadge(report.baselineRender.evaluation.overallVerdict)}</div>
          <div class="sub">${escapeHtml(report.baselineRender.imagePath)}</div>
          <div class="swatches">
            <span class="swatch" style="background:${bm.blossom.representativeSwatchHex}"></span>
            <span>Bloom ${bm.blossom.hue.meanDegrees}° (Spread ${bm.blossom.hue.spreadP90MinusP10}°, Mag ${(bm.blossom.magentaVioletFraction * 100).toFixed(1)}%, Eye ${(bm.blossom.whiteBannerEyeRatio * 100).toFixed(2)}%)</span>
          </div>
          <div class="swatches">
            <span class="swatch" style="background:${bm.foliage.representativeSwatchHex}"></span>
            <span>Leaf S=${bm.foliage.saturationMean.toFixed(2)} V=${bm.foliage.valueMean.toFixed(2)} (Silver ${(bm.foliage.silverySageFraction * 100).toFixed(1)}%)</span>
          </div>
        </div>
      </div>`)
  }
  if (report.render) {
    const rm = report.render.metrics
    renderCards.push(`
      <div class="card render-card">
        <img src="${toFileUrl(report.render.imagePath)}" alt="${escapeHtml(report.render.label)}" />
        <div class="meta">
          <div class="title">${escapeHtml(report.render.label)} · ${statusBadge(report.render.evaluation.overallVerdict)}</div>
          <div class="sub">${escapeHtml(report.render.imagePath)}</div>
          <div class="swatches">
            <span class="swatch" style="background:${rm.blossom.representativeSwatchHex}"></span>
            <span>Bloom ${rm.blossom.hue.meanDegrees}° (Spread ${rm.blossom.hue.spreadP90MinusP10}°, Mag ${(rm.blossom.magentaVioletFraction * 100).toFixed(1)}%, Eye ${(rm.blossom.whiteBannerEyeRatio * 100).toFixed(2)}%)</span>
          </div>
          <div class="swatches">
            <span class="swatch" style="background:${rm.foliage.representativeSwatchHex}"></span>
            <span>Leaf S=${rm.foliage.saturationMean.toFixed(2)} V=${rm.foliage.valueMean.toFixed(2)} (Silver ${(rm.foliage.silverySageFraction * 100).toFixed(1)}%)</span>
          </div>
        </div>
      </div>`)
  }

  const checkRows = (report.render?.evaluation?.checks || [])
    .map(
      (check) => `
      <tr>
        <td><strong>${escapeHtml(check.title)}</strong><div class="small">${escapeHtml(check.gapSummary)}</div></td>
        <td>${statusBadge(check.status)}</td>
        <td><code>${escapeHtml(check.measured)}</code></td>
        <td><code>${escapeHtml(check.referenceTarget)}</code></td>
        <td>${
          check.recommendedFixes.length
            ? `<ul>${check.recommendedFixes.map((fix) => `<li>${escapeHtml(fix)}</li>`).join('')}</ul>`
            : '<span class="small">No fix needed</span>'
        }</td>
      </tr>`
    )
    .join('\n')

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Botanical Photorealism Audit · ${escapeHtml(report.species)}</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #fafafa; color: #18181b; line-height: 1.45; }
    h1, h2 { margin: 0 0 12px 0; font-weight: 600; }
    .summary { display: flex; flex-wrap: wrap; gap: 16px; margin: 16px 0 24px 0; padding: 16px; background: #ffffff; border: 1px solid #e4e4e7; border-radius: 4px; }
    .summary-item { min-width: 180px; }
    .summary-label { font-size: 12px; color: #71717a; text-transform: uppercase; letter-spacing: 0.04em; }
    .summary-value { font-size: 18px; font-weight: 600; margin-top: 2px; }
    .split { display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; align-items: start; margin-bottom: 28px; }
    .ref-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
    .render-stack { display: flex; flex-direction: column; gap: 12px; }
    .card { background: #ffffff; border: 1px solid #e4e4e7; border-radius: 4px; overflow: hidden; }
    .card img { width: 100%; height: 220px; object-fit: cover; display: block; background: #18181b; }
    .render-card img { height: 300px; object-fit: contain; background: #18181b; }
    .meta { padding: 10px 12px; font-size: 13px; }
    .title { font-weight: 600; margin-bottom: 4px; }
    .sub { color: #52525b; font-size: 12px; margin-bottom: 6px; word-break: break-all; }
    .swatches { display: flex; align-items: center; gap: 6px; font-size: 12px; margin-top: 4px; }
    .swatch { width: 14px; height: 14px; border-radius: 3px; border: 1px solid rgba(0,0,0,0.2); display: inline-block; flex-shrink: 0; }
    table { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e4e4e7; border-radius: 4px; font-size: 13px; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid #e4e4e7; vertical-align: top; }
    th { background: #f4f4f5; font-weight: 600; }
    tr:nth-child(even) td { background: #fafafa; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
    ul { margin: 0; padding-left: 18px; }
    .small { font-size: 12px; color: #52525b; margin-top: 3px; }
    a { color: #4f46e5; text-decoration: none; }
  </style>
</head>
<body>
  <h1>Botanical Photorealism Audit · ${escapeHtml(report.species)}${report.commonName ? ` (${escapeHtml(report.commonName)})` : ''}</h1>
  <div class="summary">
    <div class="summary-item">
      <div class="summary-label">Overall Verdict</div>
      <div class="summary-value">${statusBadge(report.render?.evaluation?.overallVerdict || 'NO_RENDER')}</div>
    </div>
    <div class="summary-item">
      <div class="summary-label">Checks</div>
      <div class="summary-value">${report.render ? `${report.render.evaluation.passCount} PASS · ${report.render.evaluation.warnCount} WARN · ${report.render.evaluation.failCount} FAIL` : 'Reference Only'}</div>
    </div>
    <div class="summary-item">
      <div class="summary-label">iNaturalist Reference Median</div>
      <div class="summary-value">
        <span class="swatch" style="background:${report.referenceAggregate.blossom.representativeSwatchHex}"></span>
        Bloom ${report.referenceAggregate.blossom.hueMeanMedianDegrees}° ·
        <span class="swatch" style="background:${report.referenceAggregate.foliage.representativeSwatchHex}"></span>
        Leaf S=${report.referenceAggregate.foliage.saturationMedian.toFixed(2)}
      </div>
    </div>
    <div class="summary-item">
      <div class="summary-label">Generated</div>
      <div class="summary-value" style="font-size:14px;">${escapeHtml(report.generatedAt)}</div>
    </div>
  </div>

  <div class="split">
    <div>
      <h2>Real Research-Grade iNaturalist Photos (${report.referencePhotos.length})</h2>
      <div class="ref-grid">${refCards}</div>
    </div>
    <div>
      <h2>Rendered Still Comparison</h2>
      <div class="render-stack">${renderCards.join('\n') || '<div class="card"><div class="meta">No render provided.</div></div>'}</div>
    </div>
  </div>

  <h2>Objective Botanical Gap Metrics</h2>
  <table>
    <thead>
      <tr>
        <th style="width:22%;">Metric</th>
        <th style="width:8%;">Status</th>
        <th style="width:23%;">Measured (Render)</th>
        <th style="width:22%;">Real-Photo Target</th>
        <th style="width:25%;">Actionable Fixes</th>
      </tr>
    </thead>
    <tbody>
      ${checkRows}
    </tbody>
  </table>
</body>
</html>`
}

async function main() {
  const options = parseArguments(process.argv.slice(2))
  const slug = slugifySpecies(options.species)
  const referenceDirectory = path.join(options.referenceRoot, slug)
  const outputDirectory = options.outputDirectory || path.join(DEFAULT_AUDIT_ROOT, slug)
  fs.mkdirSync(outputDirectory, { recursive: true })

  console.log(`[audit] Fetching/loading iNaturalist research-grade photos for "${options.species}" -> ${referenceDirectory}`)
  const { metadataPath, metadata, fromCache } = await fetchInaturalistReferencePhotos(
    options.species,
    referenceDirectory,
    options.maximumPhotos,
    options.forceRefresh
  )
  console.log(
    `[audit] Loaded ${metadata.photos.length} reference photos (${fromCache ? 'cached' : 'fresh download'}) | metadata: ${metadataPath}`
  )

  const referencePhotos = metadata.photos.map((photo) => {
    const localPath = path.join(referenceDirectory, photo.filename)
    const metrics = analyzeBotanicalImage(localPath, { excludeHudChrome: false })
    return { ...photo, localPath, metrics }
  })
  const referenceAggregate = aggregateReferenceMetrics(referencePhotos.map((entry) => entry.metrics))

  let renderReport = null
  if (options.render) {
    if (!fs.existsSync(options.render)) {
      throw new Error(`Render image not found: ${options.render}`)
    }
    const renderMetrics = analyzeBotanicalImage(options.render, { excludeHudChrome: true })
    const evaluation = evaluatePhotorealismGaps(referenceAggregate, renderMetrics)
    renderReport = {
      label: options.label,
      imagePath: options.render,
      metrics: renderMetrics,
      evaluation,
    }
  }

  let baselineReport = null
  if (options.baselineRender) {
    if (!fs.existsSync(options.baselineRender)) {
      throw new Error(`Baseline render image not found: ${options.baselineRender}`)
    }
    const baselineMetrics = analyzeBotanicalImage(options.baselineRender, { excludeHudChrome: true })
    const evaluation = evaluatePhotorealismGaps(referenceAggregate, baselineMetrics)
    baselineReport = {
      label: options.baselineLabel,
      imagePath: options.baselineRender,
      metrics: baselineMetrics,
      evaluation,
    }
  }

  const report = {
    generatedAt: new Date().toISOString(),
    species: options.species,
    slug,
    commonName: metadata.commonName || '',
    taxonId: metadata.taxonId || null,
    referenceDirectory,
    metadataPath,
    referenceAggregate,
    referencePhotos,
    baselineRender: baselineReport,
    render: renderReport,
  }

  const jsonPath = path.join(outputDirectory, 'audit-report.json')
  const htmlPath = path.join(outputDirectory, 'contact-sheet.html')
  fs.writeFileSync(jsonPath, JSON.stringify(report, null, 2))
  fs.writeFileSync(htmlPath, generateContactSheetHtml(report))

  console.log(`[audit] Reference median -> Bloom hue ${referenceAggregate.blossom.hueMeanMedianDegrees}° (spread ${referenceAggregate.blossom.hueSpreadMedianDegrees}°, magenta ${(referenceAggregate.blossom.magentaVioletMedianFraction * 100).toFixed(1)}%, white eye ${(referenceAggregate.blossom.whiteBannerEyeMedianRatio * 100).toFixed(2)}%) | Foliage S=${referenceAggregate.foliage.saturationMedian} V=${referenceAggregate.foliage.valueMedian} (silvery-sage ${(referenceAggregate.foliage.silverySageMedianFraction * 100).toFixed(1)}%)`)

  if (renderReport) {
    const evalResult = renderReport.evaluation
    console.log(
      `[audit] ${renderReport.label} verdict: ${evalResult.overallVerdict} (${evalResult.passCount} PASS, ${evalResult.warnCount} WARN, ${evalResult.failCount} FAIL)`
    )
    for (const check of evalResult.checks) {
      console.log(`  [${check.status}] ${check.title}: ${check.measured} (target: ${check.referenceTarget})`)
    }
  }

  console.log(`[audit] Wrote JSON report: ${jsonPath}`)
  console.log(`[audit] Wrote HTML contact sheet: ${htmlPath}`)
}

main().catch((error) => {
  console.error(`[audit] Error: ${error.stack || error.message}`)
  process.exit(1)
})
