import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { hasValidImageSignature, validateUploadFile } from '../src/lib/upload-validation.ts'
import { deriveSystemStatus } from '../src/lib/status-helpers.ts'
import {
  categoriesResponseSchema,
  healthResponseSchema,
  inspectResponseSchema,
  loginFormSchema,
} from '../src/lib/schemas/api.ts'
import { zodV4Resolver } from '../src/lib/schemas/zod-resolver.ts'

describe('Frontend schema, validation, and status helpers', () => {
  it('validates login forms without throwing uncaught ZodError', async () => {
    const resolver = zodV4Resolver(loginFormSchema)
    const emptyRes = await resolver(
      { email: '', password: '', rememberDevice: false },
      undefined,
      { fields: {}, shouldUseNativeValidation: false },
    )
    assert.ok(emptyRes.errors.email?.message)
    assert.ok(emptyRes.errors.password?.message)

    const validRes = await resolver(
      { email: 'admin@plant.local', password: 'Password1!', rememberDevice: false },
      undefined,
      { fields: {}, shouldUseNativeValidation: false },
    )
    assert.deepEqual(validRes.errors, {})
    assert.equal(validRes.values.email, 'admin@plant.local')
  })

  it('parses canonical /categories including Toothbrush A2 uncalibrated state', () => {
    const sample = {
      runtime_mode: 'APPLICATION_DEMO',
      protocol: 'PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE',
      benchmark_demo_mode: true,
      total: 2,
      available_count: 2,
      categories: {
        bottle: {
          available: true,
          trained: true,
          calibration_status: 'CALIBRATED_NORMAL_ONLY',
          threshold: 31.5596,
          threshold_artifact_id: 'thresh_phase6c_patchcore_a2_normal_cal_v1_bottle',
          model_id: 'phase6c_rev1__patchcore_a2__bottle__v1',
          protocol: 'PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE',
          protocols_available: ['PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE'],
        },
        toothbrush: {
          available: true,
          trained: true,
          calibration_status: 'NOT_CALIBRATABLE_AT_TARGET_ALPHA',
          threshold: null,
          threshold_artifact_id: null,
          model_id: 'phase6c_rev1__patchcore_a2__toothbrush__v1',
          protocol: 'PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE',
          protocols_available: ['PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE'],
        },
      },
    }
    const parsed = categoriesResponseSchema.parse(sample)
    assert.equal(parsed.categories.bottle.trained, true)
    assert.equal(parsed.categories.toothbrush.threshold, null)
    assert.equal(parsed.categories.toothbrush.calibration_status, 'NOT_CALIBRATABLE_AT_TARGET_ALPHA')
  })

  it('parses /inspect response with UNTHRESHOLDED and YOLO detections', () => {
    const payload = {
      filename: 'tb.png',
      category: 'toothbrush',
      status: 'UNTHRESHOLDED',
      defect_type: null,
      confidence: null,
      raw_anomaly_score: 29.4,
      threshold: null,
      calibration_status: 'NOT_CALIBRATABLE_AT_TARGET_ALPHA',
      yolo_detections: [
        { class: 'bottle__broken_large', defect: 'broken_large', confidence: 0.91, bbox: [10, 20, 100, 120] },
      ],
    }
    const parsed = inspectResponseSchema.parse(payload)
    assert.equal(parsed.status, 'UNTHRESHOLDED')
    assert.equal(parsed.yolo_detections?.length, 1)
  })

  it('derives offline, unconfigured, and demo-ready status honestly', () => {
    const offline = deriveSystemStatus(undefined, { isError: true })
    assert.equal(offline.apiBadgeLabel, 'Offline')
    assert.equal(offline.backendReachable, false)
    assert.equal(offline.gpuOperational, false)

    const uncfg = deriveSystemStatus(
      healthResponseSchema.parse({
        status: 'fail_closed_unconfigured',
        pipeline_ready: false,
        yolo_ready: false,
        patchcore_ready: false,
        gpu_available: true,
        gpu_inference_operational: false,
        version: '2.3.0',
      }),
    )
    assert.equal(uncfg.apiBadgeLabel, 'Not Configured')
    assert.equal(uncfg.pipelineReady, false)

    const demo = deriveSystemStatus(
      healthResponseSchema.parse({
        status: 'healthy',
        pipeline_ready: true,
        yolo_ready: true,
        patchcore_ready: true,
        benchmark_demo_mode: true,
        gpu_available: true,
        gpu_inference_operational: true,
        gpu_device_name: 'NVIDIA GeForce RTX 2050',
        version: '2.3.0',
      }),
    )
    assert.equal(demo.apiBadgeLabel, 'Demo Ready')
    assert.equal(demo.gpuOperational, true)
  })

  it('enforces magic-byte PNG/JPEG signature, zero-byte, and size limits', async () => {
    assert.equal(hasValidImageSignature(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])), 'image/png')
    assert.equal(hasValidImageSignature(new Uint8Array([0xff, 0xd8, 0xff, 0xe0])), 'image/jpeg')
    assert.equal(hasValidImageSignature(new Uint8Array([0x47, 0x49, 0x46, 0x38])), null)

    const empty = new File([], 'empty.png', { type: 'image/png' })
    const rEmpty = await validateUploadFile(empty, 1024)
    assert.equal(rEmpty.valid, false)

    const txtFake = new File([new TextEncoder().encode('plain text')], 'fake.png', { type: 'image/png' })
    const rTxt = await validateUploadFile(txtFake, 1024)
    assert.equal(rTxt.valid, false)

    const validPng = new File(
      [new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00])],
      'valid.png',
      { type: 'image/png' },
    )
    const rValid = await validateUploadFile(validPng, 1024)
    assert.equal(rValid.valid, true)

    const over = new File([new Uint8Array(2000)], 'big.png', { type: 'image/png' })
    const rOver = await validateUploadFile(over, 1024)
    assert.equal(rOver.valid, false)
  })
})
