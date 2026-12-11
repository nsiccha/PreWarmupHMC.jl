# Public synthetic model shared by numerical and portable chart checks.
const CENTRE_MODEL = @rkppl begin
    theta ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    bend = theta * theta
    prediction = z .+ bend
    y .~ Normal.(prediction, noise)
    forbidden = sum(z .* z)
end
