import { request } from '@/utils/request'

const onboarding = {
    queryOnboardingStatus() {
        return request({
            url: '/gtw/vision/Onboarding/Status',
            method: 'post',
        })
    },

    completeOnboarding() {
        return request({
            url: '/gtw/vision/Onboarding/Complete',
            method: 'post',
        })
    },

    resetOnboarding() {
        return request({
            url: '/gtw/vision/Onboarding/Reset',
            method: 'post',
        })
    },
}

export default onboarding
